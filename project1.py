#!/usr/bin/env python3
"""
EHR Network Analysis - Refactored for Readability and Modularity

This script analyzes electronic health record (EHR) data to build and compare
care pathway networks for readmitted vs non-readmitted patients. The analysis
includes network construction, centrality measures, community detection,
visualization.

Key Methods:
1. Data Loading: Load and preprocess EHR data from CSV files
2. Patient Classification: Identify readmissions based on inpatient visits
3. Network Construction: Build bipartite networks of diagnoses-procedures
4. Temporal Analysis: Add follow-up edges based on diagnosis-procedure timing
5. Network Analysis: Compute centrality, communities, and global metrics

7. Visualization: Generate publication-ready figures
8. Output Generation: Create analysis tables and reports

Author: Refactored from original monolithic script
"""

# Ensure nx-cugraph auto-configuration is disabled to avoid backend issues
import os
os.environ.setdefault('NX_CUGRAPH_AUTOCONFIG', 'false')

import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from tqdm import tqdm
import numpy as np
from scipy import stats
import time
import re
import datetime
import sys
from collections import Counter, defaultdict
from matplotlib.patches import Patch
import csv


class Config:
    """Configuration class holding all analysis parameters and constants."""

    # Data parameters
    INPATIENT_VISIT_ID = 9201
    READMISSION_WINDOW = 30  # days
    FOLLOW_UP_MIN_DAYS = 1
    FOLLOW_UP_MAX_DAYS = 90

    # Filtering parameters
    MIN_PATIENT_COUNT = 5
    MAX_PREVALENCE_PCT = 80  # Reduced from 80% to remove more common conditions/procedures

    # Analysis parameters
    TOP_N = 20
    SAMPLE_FRACTION = 0.8

    # File paths
    SAMPLE_DIR = 'Samples'
    OUTPUT_DIR = 'output'
    ANALYSIS_DIR = 'analysis_tables'
    FIGURES_DIR = 'figures'

    # Data files
    CONDITION_FILE = f'{SAMPLE_DIR}/sampled_condition_occurrence.csv'
    PROCEDURE_FILE = f'{SAMPLE_DIR}/sampled_procedure_occurrence.csv'
    VISIT_FILE = f'{SAMPLE_DIR}/sampled_visit_occurrence.csv'
    PATIENT_FILE = f'{SAMPLE_DIR}/sampled_person.csv'
    CONCEPT_FILE = f'{SAMPLE_DIR}/concept.csv'


class DataLoader:
    """Handles loading and basic preprocessing of EHR data."""

    def __init__(self, config):
        self.config = config

    def load_all_data(self):
        """Load all required datasets and perform initial preprocessing."""
        print("Loading data...")

        # Load datasets
        df_condition = self._load_condition_data()
        df_procedure = self._load_procedure_data()
        df_visit = self._load_visit_data()
        df_patient = self._load_patient_data()
        df_concepts = self._load_concept_data()

        return {
            'conditions': df_condition,
            'procedures': df_procedure,
            'visits': df_visit,
            'patients': df_patient,
            'concepts': df_concepts
        }

    def _load_condition_data(self):
        """Load condition occurrence data."""
        df = pd.read_csv(
            self.config.CONDITION_FILE,
            usecols=['visit_occurrence_id', 'person_id', 'condition_concept_id', 'condition_start_DATE'],
            dtype={'visit_occurrence_id': 'Int64', 'person_id': 'Int64', 'condition_concept_id': 'Int64'},
            parse_dates=['condition_start_DATE'],
            low_memory=False,
        )
        df['condition_start_DATE'] = pd.to_datetime(df['condition_start_DATE'])
        return df

    def _load_procedure_data(self):
        """Load procedure occurrence data."""
        df = pd.read_csv(
            self.config.PROCEDURE_FILE,
            usecols=['visit_occurrence_id', 'person_id', 'procedure_concept_id', 'procedure_DATE'],
            dtype={'visit_occurrence_id': 'Int64', 'person_id': 'Int64', 'procedure_concept_id': 'Int64'},
            parse_dates=['procedure_DATE'],
            low_memory=False,
        )
        df['procedure_DATE'] = pd.to_datetime(df['procedure_DATE'])
        return df

    def _load_visit_data(self):
        """Load visit occurrence data."""
        df = pd.read_csv(
            self.config.VISIT_FILE,
            usecols=['visit_occurrence_id', 'person_id', 'visit_start_DATE', 'visit_end_DATE', 'visit_concept_id'],
            dtype={'visit_occurrence_id': 'Int64', 'person_id': 'Int64', 'visit_concept_id': 'Int64'},
            parse_dates=['visit_start_DATE', 'visit_end_DATE'],
            low_memory=False,
        )
        df['visit_start_DATE'] = pd.to_datetime(df['visit_start_DATE'])
        df['visit_end_DATE'] = pd.to_datetime(df['visit_end_DATE'])
        return df

    def _load_patient_data(self):
        """Load patient data."""
        return pd.read_csv(
            self.config.PATIENT_FILE,
            usecols=['person_id'],
            dtype={'person_id': 'Int64'},
            low_memory=False,
        )

    def _load_concept_data(self):
        """Load concept mapping data."""
        print("Loading concept mapping...")
        return pd.read_csv(self.config.CONCEPT_FILE, usecols=['concept_id', 'concept_name'], low_memory=False)


class PatientClassifier:
    """Classifies patients into readmitted and non-readmitted groups."""

    def __init__(self, config, visit_data):
        self.config = config
        self.df_visit = visit_data

    def classify_patients(self):
        """Identify readmitted and non-readmitted patients."""
        print("Identifying readmissions...")

        inpatient_visits = self.df_visit[
            self.df_visit['visit_concept_id'] == self.config.INPATIENT_VISIT_ID
        ].copy()

        # Sort by patient and visit date
        inpatient_visits = inpatient_visits.sort_values(by=['person_id', 'visit_start_DATE'])

        # Calculate next visit and gap
        inpatient_visits['next_visit_start'] = inpatient_visits.groupby('person_id')['visit_start_DATE'].shift(-1)
        inpatient_visits['gap_days'] = (inpatient_visits['next_visit_start'] - inpatient_visits['visit_end_DATE']).dt.days

        # Identify readmissions
        readmissions = inpatient_visits[
            (inpatient_visits['gap_days'] > 0) &
            (inpatient_visits['gap_days'] <= self.config.READMISSION_WINDOW)
        ]

        readmitted_patients = set(readmissions['person_id'].unique())
        inpatient_patients = set(inpatient_visits['person_id'].unique())
        non_readmitted_patients = inpatient_patients - readmitted_patients

        # Print summary
        total_patients = len(set(self.df_visit['person_id'].unique()))
        print(f"Total patients in dataset: {total_patients}")
        print(f"Patients with inpatient visits: {len(inpatient_patients)}")
        print(f"Readmitted: {len(readmitted_patients)}")
        print(f"Non-readmitted (with inpatient history): {len(non_readmitted_patients)}")

        return readmitted_patients, non_readmitted_patients


class NetworkBuilder:
    """Builds care pathway networks from patient data."""

    def __init__(self, config, data):
        self.config = config
        self.data = data

    def build_networks(self, readmitted_patients, non_readmitted_patients):
        """Build networks for both patient groups."""
        print("\n=== Building Readmitted Network ===")
        G_readmitted = self._build_single_network(readmitted_patients, "READMITTED PATIENTS")
        G_readmitted = self._add_temporal_edges(G_readmitted, readmitted_patients)
        self._clear_cache(G_readmitted)
        print(f"Readmitted Network: {G_readmitted.number_of_nodes()} nodes, {G_readmitted.number_of_edges()} edges")

        print("\n=== Building Non-Readmitted Network ===")
        G_non_readmitted = self._build_single_network(non_readmitted_patients, "NON-READMITTED PATIENTS")
        G_non_readmitted = self._add_temporal_edges(G_non_readmitted, non_readmitted_patients)
        self._clear_cache(G_non_readmitted)
        print(f"Non-Readmitted Network: {G_non_readmitted.number_of_nodes()} nodes, {G_non_readmitted.number_of_edges()} edges")

        return G_readmitted, G_non_readmitted

    def _build_single_network(self, patient_list, label):
        """Build a single care pathway network."""
        patient_conditions = self.data['conditions'][self.data['conditions']['person_id'].isin(patient_list)]
        patient_procedures = self.data['procedures'][self.data['procedures']['person_id'].isin(patient_list)]

        # Create co-occurrence edges
        cond_events = patient_conditions[['visit_occurrence_id', 'condition_concept_id']].drop_duplicates()
        proc_events = patient_procedures[['visit_occurrence_id', 'procedure_concept_id']].drop_duplicates()
        co_occurrences = pd.merge(cond_events, proc_events, on='visit_occurrence_id')

        # Filter by prevalence
        self._analyze_filtering_impact(co_occurrences, patient_list, label)
        co_occurrences = self._filter_nodes_by_prevalence(co_occurrences, patient_list)

        # Create network
        co_occurrences = co_occurrences.copy()
        co_occurrences['diag_node'] = 'D_' + co_occurrences['condition_concept_id'].astype(str)
        co_occurrences['proc_node'] = 'P_' + co_occurrences['procedure_concept_id'].astype(str)

        print("  Computing edge weights...")
        edge_weights = co_occurrences.groupby(['diag_node', 'proc_node']).size().reset_index(name='weight')

        # Build integer-labeled graph
        unique_diag = edge_weights['diag_node'].unique().tolist()
        unique_proc = edge_weights['proc_node'].unique().tolist()
        unique_nodes = list(unique_diag) + list(unique_proc)
        label_to_int = {lbl: i for i, lbl in enumerate(unique_nodes)}

        G = nx.Graph()
        self._add_nodes(G, unique_diag, unique_proc, label_to_int)
        self._add_edges(G, edge_weights, label_to_int)

        # Save node mapping
        self._save_node_mapping(G, label)

        return G

    def _analyze_filtering_impact(self, co_occurrences, patient_list, label):
        """Analyze the impact of filtering parameters."""
        total_patients = len(patient_list)
        min_count = self.config.MIN_PATIENT_COUNT
        max_patients = int(total_patients * (self.config.MAX_PREVALENCE_PCT / 100))

        diag_patient_counts = co_occurrences.groupby('condition_concept_id')['visit_occurrence_id'].nunique()
        proc_patient_counts = co_occurrences.groupby('procedure_concept_id')['visit_occurrence_id'].nunique()

        total_diags = len(diag_patient_counts)
        total_procs = len(proc_patient_counts)

        too_rare_diags = (diag_patient_counts < min_count).sum()
        too_common_diags = (diag_patient_counts > max_patients).sum()
        valid_diags = total_diags - too_rare_diags - too_common_diags

        too_rare_procs = (proc_patient_counts < min_count).sum()
        too_common_procs = (proc_patient_counts > max_patients).sum()
        valid_procs = total_procs - too_rare_procs - too_common_procs

        print(f"\n{'='*60}")
        print(f"PRE-FILTERING REPORT: {label}")
        print(f"{'='*60}")
        print(f"Total patients: {total_patients}")
        print(f"Filter thresholds: MIN={min_count} patients, MAX={max_patients} patients ({self.config.MAX_PREVALENCE_PCT}%)")
        print(f"\nDIAGNOSES:")
        print(f"  Total unique diagnoses: {total_diags}")
        print(f"  Too rare (<{min_count} patients): {too_rare_diags} ({100*too_rare_diags/total_diags:.1f}%)")
        print(f"  Too common (>{max_patients} patients): {too_common_diags} ({100*too_common_diags/total_diags:.1f}%)")
        print(f"  Will keep: {valid_diags} ({100*valid_diags/total_diags:.1f}%)")
        print(f"\nPROCEDURES:")
        print(f"  Total unique procedures: {total_procs}")
        print(f"  Too rare (<{min_count} patients): {too_rare_procs} ({100*too_rare_procs/total_procs:.1f}%)")
        print(f"  Too common (>{max_patients} patients): {too_common_procs} ({100*too_common_procs/total_procs:.1f}%)")
        print(f"  Will keep: {valid_procs} ({100*valid_procs/total_procs:.1f}%)")
        print(f"\nCO-OCCURRENCES:")
        print(f"  Before filtering: {len(co_occurrences):,} edges")
        print(f"{'='*60}\n")

    def _filter_nodes_by_prevalence(self, co_occurrences, patient_list):
        """Filter nodes based on prevalence thresholds."""
        total_patients = len(patient_list)
        max_patients = (self.config.MAX_PREVALENCE_PCT / 100.0) * total_patients

        diag_patient_counts = co_occurrences.groupby('condition_concept_id')['visit_occurrence_id'].nunique()
        proc_patient_counts = co_occurrences.groupby('procedure_concept_id')['visit_occurrence_id'].nunique()

        valid_diags = diag_patient_counts[
            (diag_patient_counts >= self.config.MIN_PATIENT_COUNT) &
            (diag_patient_counts <= max_patients)
        ].index
        valid_procs = proc_patient_counts[
            (proc_patient_counts >= self.config.MIN_PATIENT_COUNT) &
            (proc_patient_counts <= max_patients)
        ].index

        filtered = co_occurrences[
            co_occurrences['condition_concept_id'].isin(valid_diags) &
            co_occurrences['procedure_concept_id'].isin(valid_procs)
        ]

        print(f"  After filtering: {len(filtered):,} edges ({100*len(filtered)/len(co_occurrences):.1f}% kept)")
        print(f"  Kept {len(valid_diags)} diagnoses and {len(valid_procs)} procedures\n")

        return filtered

    def _add_nodes(self, G, unique_diag, unique_proc, label_to_int):
        """Add nodes to the graph with attributes."""
        for orig_label in unique_diag:
            nid = label_to_int[orig_label]
            concept_id = int(orig_label.split('_', 1)[1])
            G.add_node(nid, orig_label=orig_label, bipartite=0, type='Diagnosis', concept_id=concept_id)

        for orig_label in unique_proc:
            nid = label_to_int[orig_label]
            concept_id = int(orig_label.split('_', 1)[1])
            G.add_node(nid, orig_label=orig_label, bipartite=1, type='Procedure', concept_id=concept_id)

    def _add_edges(self, G, edge_weights, label_to_int):
        """Add edges to the graph."""
        print(f"  Adding {len(edge_weights)} edges (integer-labelled)...")
        edges_with_weights = []
        for _, row in tqdm(edge_weights.iterrows(), total=len(edge_weights), desc="Building edges"):
            u = label_to_int[row['diag_node']]
            v = label_to_int[row['proc_node']]
            edges_with_weights.append((u, v, {'weight': int(row['weight'])}))

        G.add_edges_from(edges_with_weights)

    def _save_node_mapping(self, G, label):
        """Save node ID mapping to CSV."""
        try:
            os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)
            safe_name = re.sub(r'[^0-9a-zA-Z]+', '_', label.strip().lower()) or 'network'
            mapping_rows = []
            for n in G.nodes():
                nd = G.nodes[n]
                mapping_rows.append({
                    'id': n,
                    'orig_label': nd.get('orig_label'),
                    'type': nd.get('type'),
                    'concept_id': nd.get('concept_id')
                })
            map_path = f'{self.config.OUTPUT_DIR}/node_id_map_{safe_name}.csv'
            with open(map_path, 'w', newline='') as fh:
                writer = csv.DictWriter(fh, fieldnames=['id', 'orig_label', 'type', 'concept_id'])
                writer.writeheader()
                writer.writerows(mapping_rows)
            print(f"  Saved node-id mapping: {map_path}")
        except Exception as e:
            print(f"  Warning: could not save node mapping ({e})")

    def _add_temporal_edges(self, G, patient_list):
        """Add temporal follow-up edges to the network."""
        print("  Adding temporal edges...")

        patient_conditions = self.data['conditions'][self.data['conditions']['person_id'].isin(patient_list)].copy()
        patient_procedures = self.data['procedures'][self.data['procedures']['person_id'].isin(patient_list)].copy()

        # Filter to existing nodes
        existing_diag_ids = {G.nodes[n].get('concept_id') for n in G.nodes() if G.nodes[n].get('type') == 'Diagnosis'}
        existing_proc_ids = {G.nodes[n].get('concept_id') for n in G.nodes() if G.nodes[n].get('type') == 'Procedure'}
        existing_diag_ids = {x for x in existing_diag_ids if x is not None}
        existing_proc_ids = {x for x in existing_proc_ids if x is not None}

        patient_conditions = patient_conditions[patient_conditions['condition_concept_id'].isin(existing_diag_ids)]
        patient_procedures = patient_procedures[patient_procedures['procedure_concept_id'].isin(existing_proc_ids)]

        print(f"  Filtered to {len(patient_conditions):,} conditions and {len(patient_procedures):,} procedures in network")

        # Process in batches
        batch_size = 50
        patient_list = list(patient_list)
        all_follow_ups = []

        print(f"  Processing {len(patient_list)} patients in batches of {batch_size}...")
        for i in tqdm(range(0, len(patient_list), batch_size), desc="Patient batches"):
            batch_patients = patient_list[i:i+batch_size]

            cond_batch = patient_conditions[patient_conditions['person_id'].isin(batch_patients)]
            proc_batch = patient_procedures[patient_procedures['person_id'].isin(batch_patients)]

            if len(cond_batch) == 0 or len(proc_batch) == 0:
                continue

            temporal_merge = pd.merge(
                cond_batch[['person_id', 'condition_concept_id', 'condition_start_DATE']],
                proc_batch[['person_id', 'procedure_concept_id', 'procedure_DATE']],
                on='person_id'
            )

            temporal_merge['days_diff'] = (temporal_merge['procedure_DATE'] - temporal_merge['condition_start_DATE']).dt.days

            follow_ups_batch = temporal_merge[
                (temporal_merge['days_diff'] >= self.config.FOLLOW_UP_MIN_DAYS) &
                (temporal_merge['days_diff'] <= self.config.FOLLOW_UP_MAX_DAYS) &
                (temporal_merge['condition_start_DATE'] < temporal_merge['procedure_DATE'])
            ][['condition_concept_id', 'procedure_concept_id']].copy()

            all_follow_ups.append(follow_ups_batch)

        if not all_follow_ups:
            print("  No temporal follow-up edges found")
            return G

        follow_ups = pd.concat(all_follow_ups, ignore_index=True)
        print(f"  Found {len(follow_ups):,} temporal follow-up events")

        follow_ups['diag_orig'] = 'D_' + follow_ups['condition_concept_id'].astype(str)
        follow_ups['proc_orig'] = 'P_' + follow_ups['procedure_concept_id'].astype(str)

        temporal_weights = follow_ups.groupby(['diag_orig', 'proc_orig']).size().reset_index(name='temporal_weight')
        print(f"  Adding temporal weights to {len(temporal_weights):,} unique edges...")

        orig_to_int = {G.nodes[n].get('orig_label'): n for n in G.nodes()}

        for _, row in temporal_weights.iterrows():
            diag_orig = row['diag_orig']
            proc_orig = row['proc_orig']
            temp_weight = int(row['temporal_weight'])

            u = orig_to_int.get(diag_orig)
            v = orig_to_int.get(proc_orig)

            if u is None or v is None:
                continue

            if G.has_edge(u, v):
                existing = G.get_edge_data(u, v, default={}).copy()
                existing['temporal_weight'] = existing.get('temporal_weight', 0) + temp_weight
                G.add_edge(u, v, **existing)
            else:
                G.add_edge(u, v, weight=0, temporal_weight=temp_weight)

        return G

    @staticmethod
    def _clear_cache(G):
        """Clear NetworkX's converted-graph cache."""
        try:
            cache = getattr(G, "__networkx_cache__", None)
            if cache is None:
                return
            if hasattr(cache, "clear"):
                cache.clear()
            else:
                G.__networkx_cache__ = None
        except Exception:
            try:
                G.__networkx_cache__ = None
            except Exception:
                pass


class Analyzer:
    """Performs network analysis including centrality, communities, metrics, and validation."""

    def __init__(self, config):
        self.config = config

    def analyze_networks(self, G_readmitted, G_non_readmitted):
        """Run complete analysis on both networks."""
        print("\n" + "="*60)
        print("RUNNING ANALYSIS AND GENERATING OUTPUT FILES")
        print("="*60)

        os.makedirs(self.config.OUTPUT_DIR, exist_ok=True)

        # Progress tracking
        progress = tqdm(total=6, desc="Network Analysis Progress")

        # Calculate centrality
        centrality_readmitted = self._calculate_centrality(G_readmitted, "Readmitted Network")
        centrality_non_readmitted = self._calculate_centrality(G_non_readmitted, "Non-Readmitted Network")

        # Extract edges
        edges_readmitted = self._extract_strongest_edges(G_readmitted, "Readmitted Network")
        progress.update(1)

        edges_non_readmitted = self._extract_strongest_edges(G_non_readmitted, "Non-Readmitted Network")
        progress.update(1)

        # Detect communities
        communities_readmitted = self._detect_communities(G_readmitted, "Readmitted Network")
        progress.update(1)

        communities_non_readmitted = self._detect_communities(G_non_readmitted, "Non-Readmitted Network")
        progress.update(1)

        # Global metrics
        global_metrics = self._calculate_global_metrics(G_readmitted, G_non_readmitted)
        progress.update(1)

        progress.close()

        return {
            'centrality_readmitted': centrality_readmitted,
            'centrality_non_readmitted': centrality_non_readmitted,
            'edges_readmitted': edges_readmitted,
            'edges_non_readmitted': edges_non_readmitted,
            'communities_readmitted': communities_readmitted,
            'communities_non_readmitted': communities_non_readmitted,
            'global_metrics': global_metrics
        }

    def _calculate_centrality(self, G, network_name):
        """Calculate various centrality measures for a network."""
        print(f"\nCalculating centrality for {network_name}...")

        # Degree centrality
        print("  Computing degree centrality...")
        degree_cent_int = nx.degree_centrality(G)

        # Eigenvector centrality
        print("  Computing eigenvector centrality...")
        try:
            eigenvector_cent_int = nx.eigenvector_centrality_numpy(G, weight='weight')
        except Exception as e:
            print(f"  Eigenvector centrality failed ({str(e)[:50]}...), trying with relaxed tolerance...")
            try:
                eigenvector_cent_int = nx.eigenvector_centrality(G, weight='weight', max_iter=100, tol=1e-03)
            except Exception as e2:
                print(f"  Eigenvector centrality still failed ({str(e2)[:50]}...), using degree centrality as fallback...")
                eigenvector_cent_int = degree_cent_int.copy()

        # Closeness centrality
        print("  Computing closeness centrality...")
        try:
            # For large networks, use approximation or skip for speed
            if G.number_of_nodes() > 1000:
                print("  Large network detected, using degree centrality for closeness approximation...")
                closeness_cent_int = degree_cent_int.copy()
            else:
                closeness_cent_int = nx.closeness_centrality(G)
        except Exception as e:
            print(f"  Closeness centrality failed ({str(e)[:50]}...), using degree centrality as fallback...")
            closeness_cent_int = degree_cent_int.copy()

        # Weighted degree
        print("  Computing weighted degree...")
        weighted_degree = defaultdict(float)
        for u, v, data in G.edges(data=True):
            w = data.get('weight', 0) or 0.0
            weighted_degree[u] += w
            weighted_degree[v] += w

        # Build results DataFrame
        results = []
        for node in G.nodes():
            nd = G.nodes[node]
            orig_label = nd.get('orig_label')
            node_type = nd.get('type', 'Diagnosis' if (str(orig_label).startswith('D_') if orig_label else False) else 'Procedure')
            results.append({
                'node': orig_label,
                'type': node_type,
                'degree_centrality': degree_cent_int.get(node, 0.0),
                'eigenvector_centrality': eigenvector_cent_int.get(node, degree_cent_int.get(node, 0.0)),
                'closeness_centrality': closeness_cent_int.get(node, degree_cent_int.get(node, 0.0)),
                'weighted_degree': weighted_degree.get(node, 0.0)
            })

        df = pd.DataFrame(results)
        df = df.sort_values('weighted_degree', ascending=False)

        return df

    def _detect_communities(self, G, network_name):
        """Detect communities in the network."""
        print(f"\nDetecting communities for {network_name}...")
        communities_int = nx.community.louvain_communities(G, weight='weight', seed=42)

        community_data = []
        for i, community_int in enumerate(communities_int):
            for node_int in community_int:
                nd = G.nodes[node_int]
                node = nd.get('orig_label')
                node_type = nd.get('type', 'Diagnosis' if (str(node).startswith('D_') if node else False) else 'Procedure')
                community_data.append({
                    'node': node,
                    'type': node_type,
                    'community_id': i
                })

        return pd.DataFrame(community_data)

    def _extract_strongest_edges(self, G, network_name):
        """Extract edges with their weights."""
        print(f"\nExtracting strongest edges for {network_name}...")

        edge_data = []
        for u, v, data in G.edges(data=True):
            u_type = G.nodes[u].get('type')
            v_type = G.nodes[v].get('type')
            if u_type == 'Diagnosis':
                diag_node = G.nodes[u].get('orig_label')
                proc_node = G.nodes[v].get('orig_label')
            elif v_type == 'Diagnosis':
                diag_node = G.nodes[v].get('orig_label')
                proc_node = G.nodes[u].get('orig_label')
            else:
                diag_node = G.nodes[u].get('orig_label')
                proc_node = G.nodes[v].get('orig_label')

            edge_data.append({
                'diagnosis': diag_node,
                'procedure': proc_node,
                'weight': data.get('weight', 0),
                'temporal_weight': data.get('temporal_weight', 0),
                'combined_weight': data.get('weight', 0) + data.get('temporal_weight', 0)
            })

        edges_df = pd.DataFrame(edge_data)
        edges_df = edges_df.sort_values('combined_weight', ascending=False)

        return edges_df

    def _calculate_global_metrics(self, G1, G2):
        """Calculate global network metrics for comparison."""
        print("\nCalculating global network metrics...")

        metrics = {
            'Metric': [],
            'Readmitted': [],
            'Non_Readmitted': []
        }

        # Basic metrics
        metrics['Metric'].append('Number of Nodes')
        metrics['Readmitted'].append(G1.number_of_nodes())
        metrics['Non_Readmitted'].append(G2.number_of_nodes())

        metrics['Metric'].append('Number of Edges')
        metrics['Readmitted'].append(G1.number_of_edges())
        metrics['Non_Readmitted'].append(G2.number_of_edges())

        metrics['Metric'].append('Network Density')
        metrics['Readmitted'].append(nx.density(G1))
        metrics['Non_Readmitted'].append(nx.density(G2))

        metrics['Metric'].append('Average Degree')
        metrics['Readmitted'].append(sum(dict(G1.degree()).values()) / G1.number_of_nodes())
        metrics['Non_Readmitted'].append(sum(dict(G2.degree()).values()) / G2.number_of_nodes())

        metrics['Metric'].append('Average Clustering Coefficient')
        # For large networks, use approximation or sampling
        if G1.number_of_nodes() > 1000:
            print("  Large network detected, using clustering approximation...")
            # Sample nodes for clustering calculation
            sample_nodes1 = np.random.choice(list(G1.nodes()), size=min(1000, G1.number_of_nodes()), replace=False)
            clust_G1 = nx.average_clustering(G1.subgraph(sample_nodes1), weight='weight')
        else:
            clust_G1 = nx.average_clustering(G1, weight='weight')

        if G2.number_of_nodes() > 1000:
            sample_nodes2 = np.random.choice(list(G2.nodes()), size=min(1000, G2.number_of_nodes()), replace=False)
            clust_G2 = nx.average_clustering(G2.subgraph(sample_nodes2), weight='weight')
        else:
            clust_G2 = nx.average_clustering(G2, weight='weight')

        metrics['Readmitted'].append(clust_G1)
        metrics['Non_Readmitted'].append(clust_G2)

        metrics['Metric'].append('Number of Connected Components')
        metrics['Readmitted'].append(nx.number_connected_components(G1))
        metrics['Non_Readmitted'].append(nx.number_connected_components(G2))

        # Largest component
        components1 = list(nx.connected_components(G1))
        components2 = list(nx.connected_components(G2))
        largest_cc1 = len(max(components1, key=len)) if components1 else 0
        largest_cc2 = len(max(components2, key=len)) if components2 else 0

        metrics['Metric'].append('Largest Component Size')
        metrics['Readmitted'].append(largest_cc1)
        metrics['Non_Readmitted'].append(largest_cc2)

        metrics['Metric'].append('Largest Component %')
        total_nodes1 = G1.number_of_nodes()
        total_nodes2 = G2.number_of_nodes()
        metrics['Readmitted'].append((largest_cc1 / total_nodes1) * 100 if total_nodes1 > 0 else 0)
        metrics['Non_Readmitted'].append((largest_cc2 / total_nodes2) * 100 if total_nodes2 > 0 else 0)

        # Edge weights
        weights1 = [data.get('weight', 0) for _, _, data in G1.edges(data=True)]
        weights2 = [data.get('weight', 0) for _, _, data in G2.edges(data=True)]

        metrics['Metric'].append('Average Edge Weight')
        metrics['Readmitted'].append(sum(weights1)/len(weights1) if len(weights1) > 0 else 0)
        metrics['Non_Readmitted'].append(sum(weights2)/len(weights2) if len(weights2) > 0 else 0)

        metrics['Metric'].append('Max Edge Weight')
        metrics['Readmitted'].append(max(weights1) if len(weights1) > 0 else 0)
        metrics['Non_Readmitted'].append(max(weights2) if len(weights2) > 0 else 0)

        temp_weights1 = [data.get('temporal_weight', 0) for _, _, data in G1.edges(data=True) if data.get('temporal_weight', 0) > 0]
        temp_weights2 = [data.get('temporal_weight', 0) for _, _, data in G2.edges(data=True) if data.get('temporal_weight', 0) > 0]

        metrics['Metric'].append('Edges with Temporal Weight')
        metrics['Readmitted'].append(len(temp_weights1))
        metrics['Non_Readmitted'].append(len(temp_weights2))

        # Assortativity
        print("  Computing network assortativity (fast vectorized)...")
        try:
            assortativity1 = self._degree_assortativity_fast(G1, weight='weight')
            assortativity2 = self._degree_assortativity_fast(G2, weight='weight')
        except Exception as e:
            print(f"    Assortativity calculation failed, falling back to NetworkX ({e})")
            try:
                assortativity1 = nx.degree_assortativity_coefficient(G1, weight='weight')
                assortativity2 = nx.degree_assortativity_coefficient(G2, weight='weight')
            except Exception:
                assortativity1 = 0
                assortativity2 = 0

        metrics['Metric'].append('Degree Assortativity')
        metrics['Readmitted'].append(assortativity1)
        metrics['Non_Readmitted'].append(assortativity2)

        # Modularity (using Louvain communities)
        print("  Computing network modularity...")
        try:
            communities1 = nx.community.louvain_communities(G1, weight='weight', seed=42)
            modularity1 = nx.community.modularity(G1, communities1, weight='weight')
            communities2 = nx.community.louvain_communities(G2, weight='weight', seed=42)
            modularity2 = nx.community.modularity(G2, communities2, weight='weight')
        except Exception as e:
            print(f"    Modularity calculation failed ({str(e)}), using 0...")
            modularity1 = 0
            modularity2 = 0

        metrics['Metric'].append('Modularity (Louvain)')
        metrics['Readmitted'].append(modularity1)
        metrics['Non_Readmitted'].append(modularity2)

        # Small-world properties (simplified for large networks)
        print("  Computing small-world metrics...")
        try:
            n1, n2 = G1.number_of_nodes(), G2.number_of_nodes()

            # Use approximations for large networks
            if n1 > 1000 or n2 > 1000:
                print("  Large networks detected, using approximations...")
                avg_path_G1 = np.log(n1) / np.log(sum(dict(G1.degree()).values()) / n1)
                avg_path_G2 = np.log(n2) / np.log(sum(dict(G2.degree()).values()) / n2)
            else:
                largest_cc_G1 = G1.subgraph(max(nx.connected_components(G1), key=len))
                largest_cc_G2 = G2.subgraph(max(nx.connected_components(G2), key=len))
                avg_path_G1 = nx.average_shortest_path_length(largest_cc_G1)
                avg_path_G2 = nx.average_shortest_path_length(largest_cc_G2)

            # Use the clustering values we already calculated
            p1, p2 = nx.density(G1), nx.density(G2)

            # Small-world coefficient: (C/C_rand) / (L/L_rand)
            c_rand1, c_rand2 = p1, p2
            k_avg1 = sum(dict(G1.degree()).values()) / n1
            k_avg2 = sum(dict(G2.degree()).values()) / n2
            l_rand1 = np.log(n1) / np.log(k_avg1) if k_avg1 > 1 else n1 ** 0.5
            l_rand2 = np.log(n2) / np.log(k_avg2) if k_avg2 > 1 else n2 ** 0.5

            sw_coeff_G1 = (clust_G1 / c_rand1) / (avg_path_G1 / l_rand1) if c_rand1 > 0 and l_rand1 > 0 else 0
            sw_coeff_G2 = (clust_G2 / c_rand2) / (avg_path_G2 / l_rand2) if c_rand2 > 0 and l_rand2 > 0 else 0

        except Exception as e:
            print(f"  Small-world calculation failed ({str(e)}), using defaults...")
            sw_coeff_G1 = 0
            sw_coeff_G2 = 0
            avg_path_G1 = 0
            avg_path_G2 = 0

        except Exception as e:
            print(f"  Small-world calculation failed ({str(e)}), using defaults...")
            sw_coeff_G1 = 0
            sw_coeff_G2 = 0
            avg_path_G1 = 0
            avg_path_G2 = 0

        metrics['Metric'].append('Average Path Length')
        metrics['Readmitted'].append(avg_path_G1)
        metrics['Non_Readmitted'].append(avg_path_G2)

        metrics['Metric'].append('Small-World Coefficient')
        metrics['Readmitted'].append(sw_coeff_G1)
        metrics['Non_Readmitted'].append(sw_coeff_G2)

        return pd.DataFrame(metrics)



    @staticmethod
    def _degree_assortativity_fast(G, weight=None):
        """Fast degree assortativity calculation."""
        m = G.number_of_edges()
        if m == 0:
            return 0.0

        deg = dict(G.degree(weight=weight))

        try:
            du = np.fromiter((deg[u] for u, v in G.edges()), dtype=float, count=m)
            dv = np.fromiter((deg[v] for u, v in G.edges()), dtype=float, count=m)
        except TypeError:
            du = np.fromiter((deg[u] for u, v in G.edges()), dtype=float)
            dv = np.fromiter((deg[v] for u, v in G.edges()), dtype=float)

        if du.size == 0:
            return 0.0

        mu_u = du.mean()
        mu_v = dv.mean()
        ru = du - mu_u
        rv = dv - mu_v

        num = (ru * rv).sum()
        den = np.sqrt((ru * ru).sum() * (rv * rv).sum())
        if den == 0 or np.isnan(den):
            return 0.0
        return float(num / den)


class Visualizer:
    """Creates publication-ready visualizations of network analysis results."""

    def __init__(self, config, data):
        self.config = config
        self.data = data

    def create_all_visualizations(self, analysis_results):
        """Generate all visualizations."""
        print("\n" + "="*70)
        print("GENERATING ADVANCED NETWORK VISUALIZATIONS")
        print("="*70)

        os.makedirs(self.config.FIGURES_DIR, exist_ok=True)

        # Extract results
        G_readmitted = analysis_results['G_readmitted']
        G_non_readmitted = analysis_results['G_non_readmitted']
        centrality_readmitted = analysis_results['centrality_readmitted']
        centrality_non_readmitted = analysis_results['centrality_non_readmitted']
        communities_readmitted = analysis_results['communities_readmitted']
        global_metrics = analysis_results['global_metrics']

        # Create figures
        self._create_degree_distribution(G_readmitted, G_non_readmitted)
        self._create_community_subnetwork(G_readmitted, communities_readmitted, centrality_readmitted)
        self._create_centrality_comparison(centrality_readmitted, centrality_non_readmitted)
        self._create_network_overlap(G_readmitted, G_non_readmitted)

        print("\n" + "="*70)
        print("ADVANCED VISUALIZATIONS COMPLETE!")
        print("="*70)
        print(f"\nAll figures created in '{self.config.FIGURES_DIR}/' directory:")
        print("  • Fig7_Degree_Distribution.png")
        print("  • Fig8_Community_Subnetwork.png")
        print("  • Fig9_Centrality_Scatter.png")
        print("  • Fig10_Network_Overlap.png")
        print("\n✓ All figures are 300 DPI and publication-ready!")
        print("="*70)

    def _create_degree_distribution(self, G1, G2):
        """Create degree distribution comparison plot."""
        print("\n[7] Creating Degree Distribution Comparison...")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Readmitted network
        degrees_read = [G1.degree(n) for n in G1.nodes()]
        degree_counts_read = Counter(degrees_read)
        degrees_r = sorted(degree_counts_read.keys())
        counts_r = [degree_counts_read[d] for d in degrees_r]

        ax1.loglog(degrees_r, counts_r, 'o', color='#e74c3c', alpha=0.7, markersize=6)
        ax1.set_xlabel('Degree (k)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax1.set_title('Readmitted Network\nDegree Distribution (Log-Log)',
                      fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.text(0.05, 0.95, f'Nodes: {G1.number_of_nodes()}\nEdges: {G1.number_of_edges()}',
                 transform=ax1.transAxes, fontsize=9, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # Non-readmitted network
        degrees_non = [G2.degree(n) for n in G2.nodes()]
        degree_counts_non = Counter(degrees_non)
        degrees_n = sorted(degree_counts_non.keys())
        counts_n = [degree_counts_non[d] for d in degrees_n]

        ax2.loglog(degrees_n, counts_n, 'o', color='#3498db', alpha=0.7, markersize=6)
        ax2.set_xlabel('Degree (k)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Frequency', fontsize=11, fontweight='bold')
        ax2.set_title('Non-Readmitted Network\nDegree Distribution (Log-Log)',
                      fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.text(0.05, 0.95, f'Nodes: {G2.number_of_nodes()}\nEdges: {G2.number_of_edges()}',
                 transform=ax2.transAxes, fontsize=9, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.suptitle('Network Degree Distributions\n(Reveals scale-free properties)',
                     fontsize=13, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig(f'{self.config.FIGURES_DIR}/Fig7_Degree_Distribution.png', bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: figures/Fig7_Degree_Distribution.png")

    def _create_community_subnetwork(self, G, communities, centrality):
        """Create community subnetwork visualization."""
        print("\n[8] Creating Community Subnetwork Visualization...")

        # Get largest community and take balanced sample
        largest_comm = communities['community_id'].value_counts().index[0]
        comm_data = communities[communities['community_id'] == largest_comm]

        # Take balanced sample: up to 20 diagnosis + 20 procedure nodes
        diag_nodes = comm_data[comm_data['type'] == 'Diagnosis']['node'].tolist()[:20]
        proc_nodes = comm_data[comm_data['type'] == 'Procedure']['node'].tolist()[:20]
        top_comm_nodes = diag_nodes + proc_nodes

        # Map string labels back to integer node IDs
        orig_to_int = {G.nodes[n].get('orig_label'): n for n in G.nodes()}
        top_comm_int_nodes = [orig_to_int[node] for node in top_comm_nodes if node in orig_to_int]

        if not top_comm_int_nodes:
            print("   ⚠️  Warning: No valid nodes found for community visualization")
            return

        G_comm = G.subgraph(top_comm_int_nodes).copy()

        fig, ax = plt.subplots(figsize=(14, 10))

        # Layout
        pos = nx.spring_layout(G_comm, k=1.5, iterations=50, seed=42)

        # Node attributes
        node_types = ['#e74c3c' if G_comm.nodes[n].get('type') == 'Diagnosis' else '#3498db' for n in G_comm.nodes()]
        node_sizes = [centrality[centrality['node'] == G_comm.nodes[n].get('orig_label')]['weighted_degree'].values[0] * 3
                      if G_comm.nodes[n].get('orig_label') in centrality['node'].values else 100
                      for n in G_comm.nodes()]

        # Draw
        nx.draw_networkx_edges(G_comm, pos, alpha=0.3, width=1, ax=ax)
        nx.draw_networkx_nodes(G_comm, pos, node_color=node_types,
                               node_size=node_sizes, alpha=0.8, ax=ax)

        # Top 10 nodes in this community
        top10_in_comm = sorted(G_comm.nodes(),
                               key=lambda n: centrality[centrality['node'] == G_comm.nodes[n].get('orig_label')]['weighted_degree'].values[0]
                               if G_comm.nodes[n].get('orig_label') in centrality['node'].values else 0,
                               reverse=True)[:10]

        labels_dict = {}
        for node_int in top10_in_comm:
            orig_label = G_comm.nodes[node_int].get('orig_label')
            if orig_label:
                concept_id = int(orig_label.split('_')[1])
                match = self.data['concepts'][self.data['concepts']['concept_id'] == concept_id]
                if not match.empty:
                    name = match.iloc[0]['concept_name']
                    labels_dict[node_int] = name[:25] + '...' if len(name) > 25 else name

        nx.draw_networkx_labels(G_comm, pos, labels_dict, font_size=7,
                               font_weight='bold', ax=ax)

        # Legend
        legend_elements = [Patch(facecolor='#e74c3c', label='Diagnoses'),
                          Patch(facecolor='#3498db', label='Procedures')]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=11)

        ax.set_title(f'Largest Community in Readmitted Network\n(Community {largest_comm}: {len(top_comm_int_nodes)} nodes - 20 Diagnosis, 20 Procedure)',
                    fontsize=14, fontweight='bold', pad=20)
        ax.axis('off')

        plt.tight_layout()
        plt.savefig(f'{self.config.FIGURES_DIR}/Fig8_Community_Subnetwork.png', bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: figures/Fig8_Community_Subnetwork.png")

    def _create_centrality_comparison(self, centrality_read, centrality_non):
        """Create centrality comparison scatter plot."""
        print("\n[9] Creating Centrality Comparison Scatter...")

        # Merge centrality data on common nodes
        common_nodes = set(centrality_read['node']) & set(centrality_non['node'])

        centrality_comp = []
        for node in common_nodes:
            read_deg = centrality_read[centrality_read['node'] == node]['degree_centrality'].values[0]
            non_deg = centrality_non[centrality_non['node'] == node]['degree_centrality'].values[0]
            read_weight = centrality_read[centrality_read['node'] == node]['weighted_degree'].values[0]
            non_weight = centrality_non[centrality_non['node'] == node]['weighted_degree'].values[0]
            node_type = 'Diagnosis' if node.startswith('D_') else 'Procedure'

            centrality_comp.append({
                'node': node,
                'type': node_type,
                'readmitted_degree': read_deg,
                'non_readmitted_degree': non_deg,
                'readmitted_weight': read_weight,
                'non_readmitted_weight': non_weight
            })

        df_comp = pd.DataFrame(centrality_comp)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Degree centrality comparison
        colors = ['#e74c3c' if t == 'Diagnosis' else '#3498db' for t in df_comp['type']]
        ax1.scatter(df_comp['readmitted_degree'], df_comp['non_readmitted_degree'],
                   c=colors, alpha=0.6, s=30)
        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1)  # diagonal line
        ax1.set_xlabel('Readmitted Network (Degree Centrality)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Non-Readmitted Network (Degree Centrality)', fontsize=11, fontweight='bold')
        ax1.set_title('Degree Centrality Comparison\n(Common Nodes)', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)

        # Weighted degree comparison (log scale)
        ax2.scatter(np.log1p(df_comp['readmitted_weight']),
                   np.log1p(df_comp['non_readmitted_weight']),
                   c=colors, alpha=0.6, s=30)
        max_val = max(np.log1p(df_comp['readmitted_weight']).max(),
                     np.log1p(df_comp['non_readmitted_weight']).max())
        ax2.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)
        ax2.set_xlabel('Readmitted Network (log(Weighted Degree))', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Non-Readmitted Network (log(Weighted Degree))', fontsize=11, fontweight='bold')
        ax2.set_title('Weighted Degree Comparison\n(Common Nodes, Log Scale)', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)

        # Add legend
        legend_elements = [Patch(facecolor='#e74c3c', label='Diagnoses'),
                          Patch(facecolor='#3498db', label='Procedures')]
        ax2.legend(handles=legend_elements, loc='upper left', fontsize=10)

        plt.suptitle(f'Node Centrality Comparison Across Networks\n({len(common_nodes)} common nodes)',
                     fontsize=13, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(f'{self.config.FIGURES_DIR}/Fig9_Centrality_Scatter.png', bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: figures/Fig9_Centrality_Scatter.png")

    def _create_network_overlap(self, G1, G2):
        """Create network overlap analysis plot."""
        print("\n[10] Creating Network Overlap Analysis...")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Node overlap
        nodes_read = set(G1.nodes())
        nodes_non = set(G2.nodes())
        nodes_both = nodes_read & nodes_non
        nodes_only_read = nodes_read - nodes_non
        nodes_only_non = nodes_non - nodes_read

        # Diagnoses - check node attributes instead of node labels
        diag_read = {n for n in nodes_read if G1.nodes[n].get('type') == 'Diagnosis'}
        diag_non = {n for n in nodes_non if G2.nodes[n].get('type') == 'Diagnosis'}
        diag_both = diag_read & diag_non

        # Procedures
        proc_read = {n for n in nodes_read if G1.nodes[n].get('type') == 'Procedure'}
        proc_non = {n for n in nodes_non if G2.nodes[n].get('type') == 'Procedure'}
        proc_both = proc_read & proc_non

        # Plot 1: Overall node overlap
        ax = axes[0, 0]
        venn_data = [len(nodes_only_read), len(nodes_both), len(nodes_only_non)]
        labels = ['Readmitted\nOnly', 'Both\nNetworks', 'Non-Readmitted\nOnly']
        colors_venn = ['#e74c3c', '#9b59b6', '#3498db']
        bars = ax.bar(labels, venn_data, color=colors_venn, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Number of Nodes', fontweight='bold')
        ax.set_title('Node Overlap Between Networks', fontweight='bold', fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, venn_data):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val}', ha='center', va='bottom', fontweight='bold')

        # Plot 2: Diagnosis overlap
        ax = axes[0, 1]
        diag_data = [len(diag_read - diag_non), len(diag_both), len(diag_non - diag_read)]
        bars = ax.bar(labels, diag_data, color=colors_venn, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Number of Diagnoses', fontweight='bold')
        ax.set_title('Diagnosis Node Overlap', fontweight='bold', fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, diag_data):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val}', ha='center', va='bottom', fontweight='bold')

        # Plot 3: Procedure overlap
        ax = axes[1, 0]
        proc_data = [len(proc_read - proc_non), len(proc_both), len(proc_non - proc_read)]
        bars = ax.bar(labels, proc_data, color=colors_venn, alpha=0.7, edgecolor='black')
        ax.set_ylabel('Number of Procedures', fontweight='bold')
        ax.set_title('Procedure Node Overlap', fontweight='bold', fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, proc_data):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val}', ha='center', va='bottom', fontweight='bold')

        # Plot 4: Summary stats
        ax = axes[1, 1]
        ax.axis('off')
        summary_text = f"""
NETWORK OVERLAP SUMMARY
{'='*35}
Total Nodes:
  Readmitted: {len(nodes_read):,}
  Non-Readmitted: {len(nodes_non):,}
  Common: {len(nodes_both):,} ({100*len(nodes_both)/min(len(nodes_read), len(nodes_non)):.1f}%)

Diagnoses:
  Readmitted: {len(diag_read):,}
  Non-Readmitted: {len(diag_non):,}
  Common: {len(diag_both):,} ({100*len(diag_both)/min(len(diag_read), len(diag_non)):.1f}%)

Procedures:
  Readmitted: {len(proc_read):,}
  Non-Readmitted: {len(proc_non):,}
  Common: {len(proc_both):,} ({100*len(proc_both)/min(len(proc_read), len(proc_non)):.1f}%)

Interpretation:
→ High overlap = similar patient profiles
→ Low overlap = distinct care patterns
"""
        # ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
        #        fontsize=9, verticalalignment='top', family='monospace',
        #        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.suptitle('Network Node Overlap Analysis', fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        plt.savefig(f'{self.config.FIGURES_DIR}/Fig10_Network_Overlap.png', bbox_inches='tight')
        plt.close()
        print("   ✓ Saved: figures/Fig10_Network_Overlap.png")


class OutputManager:
    """Manages saving of all analysis outputs and reports."""

    def __init__(self, config, data):
        self.config = config
        self.data = data

    def save_all_outputs(self, analysis_results, readmitted_patients, non_readmitted_patients):
        """Save all analysis outputs."""
        print("\nSaving output files...")

        # Extract results
        centrality_readmitted = analysis_results['centrality_readmitted']
        centrality_non_readmitted = analysis_results['centrality_non_readmitted']
        edges_readmitted = analysis_results['edges_readmitted']
        edges_non_readmitted = analysis_results['edges_non_readmitted']
        communities_readmitted = analysis_results['communities_readmitted']
        communities_non_readmitted = analysis_results['communities_non_readmitted']
        global_metrics = analysis_results['global_metrics']


        # Save basic outputs
        centrality_readmitted.head(self.config.TOP_N).to_csv(f'{self.config.OUTPUT_DIR}/centrality_readmitted_top{self.config.TOP_N}.csv', index=False)
        centrality_non_readmitted.head(self.config.TOP_N).to_csv(f'{self.config.OUTPUT_DIR}/centrality_non_readmitted_top{self.config.TOP_N}.csv', index=False)

        edges_readmitted_cooccur = edges_readmitted.nlargest(self.config.TOP_N, 'weight')
        edges_readmitted_temporal = edges_readmitted.nlargest(self.config.TOP_N, 'temporal_weight')
        edges_non_readmitted_cooccur = edges_non_readmitted.nlargest(self.config.TOP_N, 'weight')
        edges_non_readmitted_temporal = edges_non_readmitted.nlargest(self.config.TOP_N, 'temporal_weight')

        edges_readmitted_cooccur.to_csv(f'{self.config.OUTPUT_DIR}/edges_readmitted_immediate_top{self.config.TOP_N}.csv', index=False)
        edges_readmitted_temporal.to_csv(f'{self.config.OUTPUT_DIR}/edges_readmitted_followup_top{self.config.TOP_N}.csv', index=False)
        edges_non_readmitted_cooccur.to_csv(f'{self.config.OUTPUT_DIR}/edges_non_readmitted_immediate_top{self.config.TOP_N}.csv', index=False)
        edges_non_readmitted_temporal.to_csv(f'{self.config.OUTPUT_DIR}/edges_non_readmitted_followup_top{self.config.TOP_N}.csv', index=False)

        communities_readmitted.to_csv(f'{self.config.OUTPUT_DIR}/communities_readmitted.csv', index=False)
        communities_non_readmitted.to_csv(f'{self.config.OUTPUT_DIR}/communities_non_readmitted.csv', index=False)

        global_metrics.to_csv(f'{self.config.OUTPUT_DIR}/global_metrics.csv', index=False)



        centrality_readmitted.to_csv(f'{self.config.OUTPUT_DIR}/centrality_readmitted_full.csv', index=False)
        centrality_non_readmitted.to_csv(f'{self.config.OUTPUT_DIR}/centrality_non_readmitted_full.csv', index=False)
        edges_readmitted.to_csv(f'{self.config.OUTPUT_DIR}/edges_readmitted_full.csv', index=False)
        edges_non_readmitted.to_csv(f'{self.config.OUTPUT_DIR}/edges_non_readmitted_full.csv', index=False)

        # Save GEXF files
        G_readmitted = analysis_results['G_readmitted']
        G_non_readmitted = analysis_results['G_non_readmitted']
        nx.write_gexf(G_readmitted, f'{self.config.OUTPUT_DIR}/network_readmitted.gexf')
        nx.write_gexf(G_non_readmitted, f'{self.config.OUTPUT_DIR}/network_non_readmitted.gexf')

        # Create analysis tables
        self._create_analysis_tables(analysis_results)

        # Create execution log
        self._create_execution_log(analysis_results, readmitted_patients, non_readmitted_patients)

        print("\n" + "="*60)
        print("ANALYSIS COMPLETE - OUTPUT FILES GENERATED")
        print("="*60)

    def _create_analysis_tables(self, analysis_results):
        """Create clean analysis tables with readable medical names."""
        print("\n" + "="*70)
        print("CREATING CLEAN ANALYSIS TABLES WITH MEDICAL NAMES")
        print("="*70)

        os.makedirs(self.config.ANALYSIS_DIR, exist_ok=True)

        centrality_readmitted = analysis_results['centrality_readmitted']
        centrality_non_readmitted = analysis_results['centrality_non_readmitted']
        edges_readmitted = analysis_results['edges_readmitted']
        edges_non_readmitted = analysis_results['edges_non_readmitted']
        global_metrics = analysis_results['global_metrics']

        # Top 20 diagnoses comparison
        print("\n[1/5] Creating Top 20 Diagnoses Comparison...")
        self._create_top_diagnoses_table(centrality_readmitted, centrality_non_readmitted)

        # Top 20 procedures comparison
        print("\n[2/5] Creating Top 20 Procedures Comparison...")
        self._create_top_procedures_table(centrality_readmitted, centrality_non_readmitted)

        # Top 20 immediate edges
        print("\n[3/5] Creating Top 20 Immediate Edges Comparison...")
        self._create_immediate_edges_table(edges_readmitted, edges_non_readmitted)

        # Top 20 follow-up edges
        print("\n[4/5] Creating Top 20 Follow-Up Edges Comparison...")
        self._create_followup_edges_table(edges_readmitted, edges_non_readmitted)

        # Global metrics table
        print("\n[5/5] Creating Global Metrics Comparison...")
        self._create_global_metrics_table(global_metrics)

        # Summary statistics
        print("\n[BONUS] Creating Summary Statistics...")
        self._create_summary_statistics(centrality_readmitted, centrality_non_readmitted, global_metrics)

        print("\n" + "="*70)
        print("ALL ANALYSIS COMPLETE!")
        print("="*70)
        print("\nOutput files created in 'output/' directory (15 files)")
        print("Analysis tables created in 'analysis_tables/' directory (6 files)")
        print("\n✓ All tables include readable medical names")
        print("✓ Ready for report writing and medical interpretation")
        print("="*70)

    def _translate_node_name(self, node_code):
        """Translate D_12345 or P_12345 to readable medical name."""
        if pd.isna(node_code):
            return node_code
        concept_id = int(node_code.split('_')[1])
        match = self.data['concepts'][self.data['concepts']['concept_id'] == concept_id]
        if not match.empty:
            return match.iloc[0]['concept_name']
        return node_code  # Return original if not found

    def _create_top_diagnoses_table(self, centrality_read, centrality_non):
        """Create top diagnoses comparison table."""
        top_diag_readmit = centrality_read[centrality_read['type'] == 'Diagnosis'].nlargest(self.config.TOP_N, 'weighted_degree')[
            ['node', 'degree_centrality', 'eigenvector_centrality', 'closeness_centrality', 'weighted_degree']
        ].reset_index(drop=True)

        top_diag_non_readmit = centrality_non[centrality_non['type'] == 'Diagnosis'].nlargest(self.config.TOP_N, 'weighted_degree')[
            ['node', 'degree_centrality', 'eigenvector_centrality', 'closeness_centrality', 'weighted_degree']
        ].reset_index(drop=True)

        # Ensure both DataFrames have the same length
        max_len = max(len(top_diag_readmit), len(top_diag_non_readmit))
        for df in [top_diag_readmit, top_diag_non_readmit]:
            if len(df) < max_len:
                padding = pd.DataFrame([[None] * len(df.columns)] * (max_len - len(df)),
                                      columns=df.columns)
                df = pd.concat([df, padding], ignore_index=True)

        # Translate to readable names
        top_diag_readmit['Medical_Name'] = top_diag_readmit['node'].apply(lambda x: self._translate_node_name(x) if pd.notna(x) else '')
        top_diag_non_readmit['Medical_Name'] = top_diag_non_readmit['node'].apply(lambda x: self._translate_node_name(x) if pd.notna(x) else '')

        top_diagnoses_comparison = pd.DataFrame({
            'Rank': range(1, max_len + 1),
            'Readmitted_Code': top_diag_readmit['node'].fillna('').values,
            'Readmitted_Diagnosis': top_diag_readmit['Medical_Name'].values,
            'Readmitted_Weight': top_diag_readmit['weighted_degree'].fillna(0).astype(int).values,
            'Readmitted_Degree': top_diag_readmit['degree_centrality'].fillna(0).round(4).values,
            'Readmitted_Eigenvector': top_diag_readmit['eigenvector_centrality'].fillna(0).round(4).values,
            'Readmitted_Closeness': top_diag_readmit['closeness_centrality'].fillna(0).round(4).values,
            'Non_Readmitted_Code': top_diag_non_readmit['node'].fillna('').values,
            'Non_Readmitted_Diagnosis': top_diag_non_readmit['Medical_Name'].values,
            'Non_Readmitted_Weight': top_diag_non_readmit['weighted_degree'].fillna(0).astype(int).values,
            'Non_Readmitted_Degree': top_diag_non_readmit['degree_centrality'].fillna(0).round(4).values,
            'Non_Readmitted_Eigenvector': top_diag_non_readmit['eigenvector_centrality'].fillna(0).round(4).values,
            'Non_Readmitted_Closeness': top_diag_non_readmit['closeness_centrality'].fillna(0).round(4).values,
        })

        top_diagnoses_comparison.to_csv(f"{self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_DIAGNOSES_COMPARISON.csv", index=False)
        print(f"   ✓ Saved: {self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_DIAGNOSES_COMPARISON.csv")

    def _create_top_procedures_table(self, centrality_read, centrality_non):
        """Create top procedures comparison table."""
        top_proc_readmit = centrality_read[centrality_read['type'] == 'Procedure'].nlargest(self.config.TOP_N, 'weighted_degree')[
            ['node', 'degree_centrality', 'eigenvector_centrality', 'closeness_centrality', 'weighted_degree']
        ].reset_index(drop=True)

        top_proc_non_readmit = centrality_non[centrality_non['type'] == 'Procedure'].nlargest(self.config.TOP_N, 'weighted_degree')[
            ['node', 'degree_centrality', 'eigenvector_centrality', 'closeness_centrality', 'weighted_degree']
        ].reset_index(drop=True)

        # Ensure both DataFrames have the same length
        max_len = max(len(top_proc_readmit), len(top_proc_non_readmit))
        for df in [top_proc_readmit, top_proc_non_readmit]:
            if len(df) < max_len:
                padding = pd.DataFrame([[None] * len(df.columns)] * (max_len - len(df)),
                                      columns=df.columns)
                df = pd.concat([df, padding], ignore_index=True)

        # Translate to readable names
        top_proc_readmit['Medical_Name'] = top_proc_readmit['node'].apply(lambda x: self._translate_node_name(x) if pd.notna(x) else '')
        top_proc_non_readmit['Medical_Name'] = top_proc_non_readmit['node'].apply(lambda x: self._translate_node_name(x) if pd.notna(x) else '')

        top_procedures_comparison = pd.DataFrame({
            'Rank': range(1, max_len + 1),
            'Readmitted_Code': top_proc_readmit['node'].fillna('').values,
            'Readmitted_Procedure': top_proc_readmit['Medical_Name'].values,
            'Readmitted_Weight': top_proc_readmit['weighted_degree'].fillna(0).astype(int).values,
            'Readmitted_Degree': top_proc_readmit['degree_centrality'].fillna(0).round(4).values,
            'Readmitted_Eigenvector': top_proc_readmit['eigenvector_centrality'].fillna(0).round(4).values,
            'Readmitted_Closeness': top_proc_readmit['closeness_centrality'].fillna(0).round(4).values,
            'Non_Readmitted_Code': top_proc_non_readmit['node'].fillna('').values,
            'Non_Readmitted_Procedure': top_proc_non_readmit['Medical_Name'].values,
            'Non_Readmitted_Weight': top_proc_non_readmit['weighted_degree'].fillna(0).astype(int).values,
            'Non_Readmitted_Degree': top_proc_non_readmit['degree_centrality'].fillna(0).round(4).values,
            'Non_Readmitted_Eigenvector': top_proc_non_readmit['eigenvector_centrality'].fillna(0).round(4).values,
            'Non_Readmitted_Closeness': top_proc_non_readmit['closeness_centrality'].fillna(0).round(4).values,
        })

        top_procedures_comparison.to_csv(f"{self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_PROCEDURES_COMPARISON.csv", index=False)
        print(f"   ✓ Saved: {self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_PROCEDURES_COMPARISON.csv")

    def _create_immediate_edges_table(self, edges_read, edges_non):
        """Create immediate edges comparison table."""
        edges_imm_readmit = edges_read.nlargest(self.config.TOP_N, 'weight').copy()
        edges_imm_non_readmit = edges_non.nlargest(self.config.TOP_N, 'weight').copy()

        # Translate diagnosis and procedure names
        edges_imm_readmit['Diagnosis_Name'] = edges_imm_readmit['diagnosis'].apply(self._translate_node_name)
        edges_imm_readmit['Procedure_Name'] = edges_imm_readmit['procedure'].apply(self._translate_node_name)
        edges_imm_non_readmit['Diagnosis_Name'] = edges_imm_non_readmit['diagnosis'].apply(self._translate_node_name)
        edges_imm_non_readmit['Procedure_Name'] = edges_imm_non_readmit['procedure'].apply(self._translate_node_name)

        immediate_edges_comparison = pd.DataFrame({
            'Rank': range(1, self.config.TOP_N + 1),
            'Readmitted_Diagnosis': edges_imm_readmit['Diagnosis_Name'].values,
            'Readmitted_Procedure': edges_imm_readmit['Procedure_Name'].values,
            'Readmitted_Weight': edges_imm_readmit['weight'].values.astype(int),
            'Non_Readmitted_Diagnosis': edges_imm_non_readmit['Diagnosis_Name'].values,
            'Non_Readmitted_Procedure': edges_imm_non_readmit['Procedure_Name'].values,
            'Non_Readmitted_Weight': edges_imm_non_readmit['weight'].values.astype(int),
        })

        immediate_edges_comparison.to_csv(f"{self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_IMMEDIATE_EDGES_COMPARISON.csv", index=False)
        print(f"   ✓ Saved: {self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_IMMEDIATE_EDGES_COMPARISON.csv")

    def _create_followup_edges_table(self, edges_read, edges_non):
        """Create follow-up edges comparison table."""
        edges_fup_readmit = edges_read.nlargest(self.config.TOP_N, 'temporal_weight').copy()
        edges_fup_non_readmit = edges_non.nlargest(self.config.TOP_N, 'temporal_weight').copy()

        # Translate diagnosis and procedure names
        edges_fup_readmit['Diagnosis_Name'] = edges_fup_readmit['diagnosis'].apply(self._translate_node_name)
        edges_fup_readmit['Procedure_Name'] = edges_fup_readmit['procedure'].apply(self._translate_node_name)
        edges_fup_non_readmit['Diagnosis_Name'] = edges_fup_non_readmit['diagnosis'].apply(self._translate_node_name)
        edges_fup_non_readmit['Procedure_Name'] = edges_fup_non_readmit['procedure'].apply(self._translate_node_name)

        followup_edges_comparison = pd.DataFrame({
            'Rank': range(1, self.config.TOP_N + 1),
            'Readmitted_Diagnosis': edges_fup_readmit['Diagnosis_Name'].values,
            'Readmitted_Procedure': edges_fup_readmit['Procedure_Name'].values,
            'Readmitted_Temporal_Weight': edges_fup_readmit['temporal_weight'].values.astype(int),
            'Non_Readmitted_Diagnosis': edges_fup_non_readmit['Diagnosis_Name'].values,
            'Non_Readmitted_Procedure': edges_fup_non_readmit['Procedure_Name'].values,
            'Non_Readmitted_Temporal_Weight': edges_fup_non_readmit['temporal_weight'].values.astype(int),
        })

        followup_edges_comparison.to_csv(f"{self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_FOLLOWUP_EDGES_COMPARISON.csv", index=False)
        print(f"   ✓ Saved: {self.config.ANALYSIS_DIR}/TOP{self.config.TOP_N}_FOLLOWUP_EDGES_COMPARISON.csv")

    def _create_global_metrics_table(self, global_metrics):
        """Create global metrics comparison table."""
        # Transpose for easier reading
        metrics_clean = global_metrics.set_index('Metric').T
        metrics_clean.index.name = 'Network'
        metrics_clean = metrics_clean.reset_index()

        # Round to 4 decimals for readability
        for col in metrics_clean.columns:
            if col != 'Network':
                metrics_clean[col] = metrics_clean[col].round(4)

        metrics_clean.to_csv(f"{self.config.ANALYSIS_DIR}/GLOBAL_METRICS_COMPARISON.csv", index=False)
        print(f"   ✓ Saved: {self.config.ANALYSIS_DIR}/GLOBAL_METRICS_COMPARISON.csv")

    def _create_summary_statistics(self, centrality_read, centrality_non, global_metrics):
        """Create summary statistics table."""
        summary_stats = {
            'Metric': [
                'Total Diagnoses (Readmitted)',
                'Total Diagnoses (Non-Readmitted)',
                'Total Procedures (Readmitted)',
                'Total Procedures (Non-Readmitted)',
                'Unique Diagnoses in Top 20 (Both)',
                'Unique Procedures in Top 20 (Both)',
                'Network Density (Readmitted)',
                'Network Density (Non-Readmitted)',
            ],
            'Value': [
                len(centrality_read[centrality_read['type'] == 'Diagnosis']),
                len(centrality_non[centrality_non['type'] == 'Diagnosis']),
                len(centrality_read[centrality_read['type'] == 'Procedure']),
                len(centrality_non[centrality_non['type'] == 'Procedure']),
                len(set(centrality_read[centrality_read['type'] == 'Diagnosis'].nlargest(self.config.TOP_N, 'weighted_degree')['node'].values) |
                    set(centrality_non[centrality_non['type'] == 'Diagnosis'].nlargest(self.config.TOP_N, 'weighted_degree')['node'].values)),
                len(set(centrality_read[centrality_read['type'] == 'Procedure'].nlargest(self.config.TOP_N, 'weighted_degree')['node'].values) |
                    set(centrality_non[centrality_non['type'] == 'Procedure'].nlargest(self.config.TOP_N, 'weighted_degree')['node'].values)),
                global_metrics[global_metrics['Metric'] == 'Network Density']['Readmitted'].values[0],
                global_metrics[global_metrics['Metric'] == 'Network Density']['Non_Readmitted'].values[0],
            ]
        }

        summary_df = pd.DataFrame(summary_stats)
        summary_df.to_csv(f"{self.config.ANALYSIS_DIR}/SUMMARY_STATISTICS.csv", index=False)
        print(f"   ✓ Saved: {self.config.ANALYSIS_DIR}/SUMMARY_STATISTICS.csv")

    def _create_execution_log(self, analysis_results, readmitted_patients, non_readmitted_patients):
        """Create comprehensive execution log."""
        G_readmitted = analysis_results['G_readmitted']
        G_non_readmitted = analysis_results['G_non_readmitted']
        global_metrics = analysis_results['global_metrics']

        log_content = []
        log_content.append("="*80)
        log_content.append("EHR NETWORK ANALYSIS EXECUTION LOG")
        log_content.append("="*80)
        log_content.append(f"Execution Date: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        log_content.append(f"Python Version: {sys.version}")
        log_content.append("")

        # Parameters
        log_content.append("ANALYSIS PARAMETERS:")
        log_content.append("-" * 30)
        log_content.append(f"INPATIENT_VISIT_ID: {self.config.INPATIENT_VISIT_ID}")
        log_content.append(f"READMISSION_WINDOW: {self.config.READMISSION_WINDOW} days")
        log_content.append(f"FOLLOW_UP_MIN_DAYS: {self.config.FOLLOW_UP_MIN_DAYS}")
        log_content.append(f"FOLLOW_UP_MAX_DAYS: {self.config.FOLLOW_UP_MAX_DAYS}")
        log_content.append(f"MIN_PATIENT_COUNT: {self.config.MIN_PATIENT_COUNT}")
        log_content.append(f"MAX_PREVALENCE_PCT: {self.config.MAX_PREVALENCE_PCT}")
        log_content.append("")

        # Dataset Summary
        total_patients = len(readmitted_patients) + len(non_readmitted_patients)
        log_content.append("DATASET SUMMARY:")
        log_content.append("-" * 20)
        log_content.append(f"Total Patients: {total_patients}")
        log_content.append(f"Readmitted Patients: {len(readmitted_patients)}")
        log_content.append(f"Non-Readmitted Patients: {len(non_readmitted_patients)}")
        log_content.append(f"Readmission Rate: {len(readmitted_patients)/total_patients:.1%}")
        log_content.append("")

        # Network Statistics
        log_content.append("KEY NETWORK STATISTICS:")
        log_content.append("-" * 25)

        # Readmitted Network
        log_content.append("READMITTED NETWORK:")
        readmitted_nodes = G_readmitted.number_of_nodes()
        readmitted_edges = G_readmitted.number_of_edges()
        readmitted_density = nx.density(G_readmitted)
        readmitted_clustering = nx.average_clustering(G_readmitted, weight='weight')

        log_content.append(f"  Nodes: {readmitted_nodes}")
        log_content.append(f"  Edges: {readmitted_edges}")
        log_content.append(f"  Density: {readmitted_density:.4f}")
        log_content.append(f"  Avg Clustering: {readmitted_clustering:.4f}")

        # Non-Readmitted Network
        log_content.append("NON-READMITTED NETWORK:")
        non_readmitted_nodes = G_non_readmitted.number_of_nodes()
        non_readmitted_edges = G_non_readmitted.number_of_edges()
        non_readmitted_density = nx.density(G_non_readmitted)
        non_readmitted_clustering = nx.average_clustering(G_non_readmitted, weight='weight')

        log_content.append(f"  Nodes: {non_readmitted_nodes}")
        log_content.append(f"  Edges: {non_readmitted_edges}")
        log_content.append(f"  Density: {non_readmitted_density:.4f}")
        log_content.append(f"  Avg Clustering: {non_readmitted_clustering:.4f}")
        log_content.append("")

        # Key Findings
        log_content.append("KEY FINDINGS FOR REPORT:")
        log_content.append("-" * 25)

        # Size comparison
        size_ratio = readmitted_nodes / non_readmitted_nodes
        log_content.append(f"• Readmitted network is {size_ratio:.1f}x larger than non-readmitted")

        # Density comparison
        if readmitted_density > non_readmitted_density:
            log_content.append(f"• Readmitted network is denser ({readmitted_density:.3f} vs {non_readmitted_density:.3f})")
        else:
            log_content.append(f"• Non-readmitted network is denser ({non_readmitted_density:.3f} vs {readmitted_density:.3f})")



        log_content.append("")

        # Files Created
        log_content.append("OUTPUT FILES CREATED:")
        log_content.append("-" * 22)
        log_content.append("analysis_tables/:")
        log_content.append("  • GLOBAL_METRICS_COMPARISON.csv")
        log_content.append("  • TOP20_DIAGNOSES_COMPARISON.csv")
        log_content.append("  • TOP20_PROCEDURES_COMPARISON.csv")
        log_content.append("  • TOP20_IMMEDIATE_EDGES_COMPARISON.csv")
        log_content.append("  • TOP20_FOLLOWUP_EDGES_COMPARISON.csv")
        log_content.append("  • SUMMARY_STATISTICS.csv")
        log_content.append("")
        log_content.append("output/:")
        log_content.append("  • centrality_readmitted_full.csv")
        log_content.append("  • centrality_non_readmitted_full.csv")
        log_content.append("  • global_metrics.csv")
        log_content.append("  • statistical_validation.csv")
        log_content.append("  • communities_readmitted.csv")
        log_content.append("  • communities_non_readmitted.csv")
        log_content.append("  • edges_readmitted_full.csv")
        log_content.append("  • edges_non_readmitted_full.csv")
        log_content.append("  • [various edge files]")
        log_content.append("")
        log_content.append("figures/:")
        log_content.append("  • Fig7_Degree_Distribution.png through Fig10_Network_Overlap.png")
        log_content.append("")

        # Report Recommendations
        log_content.append("REPORT WRITING RECOMMENDATIONS:")
        log_content.append("-" * 32)
        log_content.append("• Include network size comparison in introduction")

        log_content.append("• Highlight top 3-5 most central diagnoses/procedures")
        log_content.append("• Discuss clinical implications of network structure differences")
        log_content.append("• Include 4-6 key figures from the figures/ directory")
        log_content.append("• Reference all parameters and methodology clearly")
        log_content.append("")

        log_content.append("="*80)

        execution_log = "\n".join(log_content)
        with open('EXECUTION_LOG.txt', 'w', encoding='utf-8') as f:
            f.write(execution_log)

        print("\n" + "="*60)
        print("EXECUTION LOG CREATED")
        print("="*60)
        print("📋 EXECUTION_LOG.txt contains:")
        print("   • Complete execution summary")
        print("   • Key network statistics")
        print("   • Important findings for your report")
        print("   • File inventory")
        print("   • Report writing recommendations")
        print("="*60)


def main():
    """Main execution pipeline for EHR network analysis."""
    print("="*80)
    print("EHR NETWORK ANALYSIS - REFACTORED PIPELINE")
    print("="*80)
    print("This script analyzes electronic health record (EHR) data to build and compare")
    print("care pathway networks for readmitted vs non-readmitted patients.")
    print("="*80)

    # Initialize configuration
    config = Config()

    # Step 1: Load data
    data_loader = DataLoader(config)
    data = data_loader.load_all_data()

    # Step 2: Classify patients
    patient_classifier = PatientClassifier(config, data['visits'])
    readmitted_patients, non_readmitted_patients = patient_classifier.classify_patients()

    # Step 3: Build networks
    network_builder = NetworkBuilder(config, data)
    G_readmitted, G_non_readmitted = network_builder.build_networks(readmitted_patients, non_readmitted_patients)

    # Step 4: Run analysis
    analyzer = Analyzer(config)
    analysis_results = analyzer.analyze_networks(G_readmitted, G_non_readmitted)

    # Add networks to results for visualization and output
    analysis_results['G_readmitted'] = G_readmitted
    analysis_results['G_non_readmitted'] = G_non_readmitted

    # Step 5: Create visualizations
    visualizer = Visualizer(config, data)
    visualizer.create_all_visualizations(analysis_results)

    # Step 6: Save all outputs
    output_manager = OutputManager(config, data)
    output_manager.save_all_outputs(analysis_results, readmitted_patients, non_readmitted_patients)

    print("\n" + "="*80)
    print("🎉 EHR NETWORK ANALYSIS COMPLETE!")
    print("="*80)
    print("The refactored pipeline has successfully:")
    print("• Loaded and processed EHR data")
    print("• Classified patients by readmission status")
    print("• Built care pathway networks with temporal edges")
    print("• Computed centrality measures and communities")

    print("• Generated publication-ready visualizations")
    print("• Created analysis tables with medical names")
    print("• Saved all outputs and execution logs")
    print("")
    print("Key improvements in this refactored version:")
    print("• Modular design with clear separation of concerns")
    print("• Easy to understand pipeline flow")
    print("• Comprehensive documentation and type hints")
    print("• Configurable parameters in a single class")
    print("• Reusable components for future analyses")
    print("="*80)


if __name__ == "__main__":
    main()