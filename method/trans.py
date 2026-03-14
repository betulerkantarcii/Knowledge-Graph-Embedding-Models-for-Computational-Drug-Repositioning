#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 28 12:15:22 2024

@author: betulerkantarci
"""


import argparse

# Define the argument parser
parser = argparse.ArgumentParser(description="Run Trans models with configurable parameters.")
parser.add_argument('--model', type=str, default='TransD', help="Model to use, e.g., 'TransD'")
parser.add_argument('--embedding_dim', type=int, default=100, help="Dimension of the embeddings")
parser.add_argument('--save_model_path', type=str, default='/path/to/save/model.pt', help="Path to save the model's state dictionary")
parser.add_argument('--save_result_path', type=str, default='/path/to/save/result.csv', help="Path to save the result CSV file")

# Parse arguments
args = parser.parse_args()


# Import necessary libraries
from pykeen.pipeline import pipeline
import torch
from pykeen.triples import TriplesFactory
from pykeen.evaluation import RankBasedEvaluator

# Load your prepped data
import pandas as pd
import numpy as np

import warnings
import pandas as pd
import seaborn as sns

# Ignore the specific warning
warnings.filterwarnings("ignore", category=FutureWarning, message="use_inf_as_na option is deprecated")

from pykeen.sampling import NegativeSampler
from pykeen.typing import MappedTriples
from typing import Dict, Optional, Any, Mapping    


# Set device to GPU if available, otherwise use CPU
if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')
    
print(f"Using device: {device}")

# Prepare training and validation triples
df_positive = pd.read_csv('/home/ubuntu/thesis_project/positive_dataset.csv')
#df_positive = df_positive.head(100)
df_positive = df_positive[['SUBJECT_CUI', 'PREDICATE', 'OBJECT_CUI']]

# Prepare testing triples
df_test = pd.read_csv('/home/ubuntu/thesis_project/test_dataset.csv')
#df_test = df_test.head(10)
df_test = df_test[['SUBJECT_CUI', 'PREDICATE', 'OBJECT_CUI']]


# Combine the positive and test triples to ensure all entities and relations are included
combined_triples = pd.concat([df_positive, df_test]).values

# Create a TriplesFactory from the combined triples
combined_factory = TriplesFactory.from_labeled_triples(triples=combined_triples)

# Now create separate TriplesFactories for training and testing using the unified mapping
triples_factory = TriplesFactory.from_labeled_triples(
    triples=df_positive.values,
    entity_to_id=combined_factory.entity_to_id,
    relation_to_id=combined_factory.relation_to_id
)

testing = TriplesFactory.from_labeled_triples(
    triples=df_test.values,
    entity_to_id=combined_factory.entity_to_id,
    relation_to_id=combined_factory.relation_to_id
)


# Split into training and validation sets
training, validation = triples_factory.split(ratios=(.9, .1))


df_positive_entity = pd.read_csv('/home/ubuntu/thesis_project/positive_dataset.csv') #ADD
df_test_entity = pd.read_csv('/home/ubuntu/thesis_project/test_dataset.csv') #ADD

df = pd.concat([df_positive_entity, df_test_entity], ignore_index=True) #ADD-CHANGE

# Concatenate SUBJECT_CUI and OBJECT_CUI to get unique entities
entities = pd.concat([df['SUBJECT_CUI'], df['OBJECT_CUI']]).unique()

# Initialize a dictionary to map entities to their types
entity_types_map = {}

# Initialize a set to gather unique semtypes
unique_semtypes = set()
count=0
# Iterate through the DataFrame to populate the entity_types_map and unique semtypes
for _, row in df.iterrows():
    subject_cui = row['SUBJECT_CUI']
    object_cui = row['OBJECT_CUI']
    subject_semtype = row['SUBJECT_SEMTYPE'].split(',')[0]  # Take the first type if multiple
    object_semtype = row['OBJECT_SEMTYPE'].split(',')[0]  # Take the first type if multiple

    # Add the semtypes to the unique set
    unique_semtypes.add(subject_semtype)
    unique_semtypes.add(object_semtype)
    
    # Add to entity_types_map if the entity is not already in the dictionary
    if subject_cui not in entity_types_map:
        entity_types_map[subject_cui] = subject_semtype
    if object_cui not in entity_types_map:
        entity_types_map[object_cui] = object_semtype

# Create a mapping from unique semtypes to unique integers
semtype_to_int = {semtype: idx for idx, semtype in enumerate(unique_semtypes)}

# Initialize a dictionary to store entity_id to entity_type (int) mappings
entity_types = {}

# Get entity-to-id mapping from the triples factory
entity_to_id = combined_factory.entity_to_id #CHANGE - triples_factory

# Iterate over the triples factory's entities and map them to the corresponding integer types
for entity, entity_id in entity_to_id.items():
    if entity in entity_types_map:
        # Convert the entity's semtype to its corresponding unique integer
        entity_semtype = entity_types_map[entity]
        entity_types[entity_id] = semtype_to_int[entity_semtype]
    else:
        # If the entity is not found in the map, assign a default type (e.g., -1 or a placeholder)
        count+=1



class CustomNegativeSampler(NegativeSampler):
    def __init__(
        self,
        *,
        mapped_triples: MappedTriples,
        num_entities: Optional[int] = None,
        num_relations: Optional[int] = None,
        num_negs_per_pos: Optional[int] = None,
        filtered: bool = False,
        filterer: Optional[Any] = None,
        filterer_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """
        Initialize the custom negative sampler.

        :param mapped_triples: The positive training triples.
        :param num_entities: The number of entities. If None, inferred from triples.
        :param num_relations: The number of relations. If None, inferred from triples.
        :param num_negs_per_pos: Number of negative samples to make per positive triple.
        :param filtered: Whether proposed corrupted triples that are in the training data should be filtered.
        :param filterer: The filterer to use if filtered is set to True.
        :param filterer_kwargs: Additional arguments passed to the filterer upon construction.
        """
        super().__init__(
            mapped_triples=mapped_triples,
            num_entities=num_entities,
            num_relations=num_relations,
            num_negs_per_pos=num_negs_per_pos,
            filtered=filtered,
            filterer=filterer,
            filterer_kwargs=filterer_kwargs,
        )

    def corrupt_batch(self, positive_batch: torch.LongTensor) -> torch.LongTensor:
        """
        Generate negative samples from the positive batch based on entity types and keep only unique instances.
    
        :param positive_batch: A tensor of shape (batch_size, 3) containing positive triples.
        :return: A tensor of unique negative samples.
        """
        global entity_types  # Use the global entity_types
        global combined_factory
        batch_size = positive_batch.shape[0]
        num_negs_per_pos = 1  # Set the number of negative samples per positive triple
        corrupted_triples = []
    
        # Convert positive batch to a set of tuples for efficient lookup
        whole_set_triples = combined_factory.mapped_triples
        whole_set = set(map(tuple,  whole_set_triples.cpu().numpy()))
        
        # Set to store unique corrupted triples
        unique_negatives = set()
        
        # Limit for the number of attempts to find a valid corruption
        max_attempts = 50
    
        # Generate negative samples
        for i in range(num_negs_per_pos):
            for idx in range(batch_size):
                attempts = 0
                valid_corruption = False
    
                while not valid_corruption and attempts < max_attempts:
                    attempts += 1
                    # Randomly decide to corrupt the head or the tail
                    corrupt_head = torch.rand(1).item() < 0.5
    
                    candidate_triple = positive_batch[idx].clone()
    
                    if corrupt_head:
                        # Corrupt the head entity
                        original_entity = candidate_triple[0].item()
                        entity_type = entity_types[original_entity]  # Get the type of the original entity
                        # Get all entities of the same type
                        same_type_entities = [entity for entity, etype in entity_types.items() if etype == entity_type]
                        if same_type_entities:
                            corrupted_heads = torch.tensor(same_type_entities).to(positive_batch.device)
                            new_entity = corrupted_heads[torch.randint(len(corrupted_heads), (1,))]
                            candidate_triple[0] = new_entity
                    else:
                        # Corrupt the tail entity
                        original_entity = candidate_triple[2].item()
                        entity_type = entity_types[original_entity]  # Get the type of the original entity
                        # Get all entities of the same type
                        same_type_entities = [entity for entity, etype in entity_types.items() if etype == entity_type]
                        if same_type_entities:
                            corrupted_tails = torch.tensor(same_type_entities).to(positive_batch.device)
                            new_entity = corrupted_tails[torch.randint(len(corrupted_tails), (1,))]
                            candidate_triple[2] = new_entity
    
                    # Check if the candidate triple exists in the positive set and is unique
                    candidate_tuple = tuple(candidate_triple.cpu().numpy())
                    if candidate_tuple not in whole_set and candidate_tuple not in unique_negatives:
                        unique_negatives.add(candidate_tuple)
                        valid_corruption = True  # Mark as valid only if it's not a duplicate
                        corrupted_triples.append(candidate_triple)  # Add only valid corrupted triples
    
                # If the while loop exits without finding a valid corruption, skip adding this triple.
    
        # Convert the list of unique negatives back to a tensor
        unique_negatives_tensor = torch.stack(corrupted_triples) if corrupted_triples else torch.empty((0, 3), device=positive_batch.device)
        
        return unique_negatives_tensor

    

negative_sampler = CustomNegativeSampler(mapped_triples=combined_factory.mapped_triples) #CHANGE - triples_factory


#MODEL - pipeline

# Define and configure the TransD model and training pipeline using the TriplesFactory
result = pipeline(
    model=args.model,  # The model to train
    random_seed=42,
    training=training,  # Training triples
    testing=testing,  # Testing triples
    validation=validation,  # Validation triples
    training_loop='slcwa',  # Stochastic Local Closed World Assumption (SLCWA)
    model_kwargs={
        'embedding_dim': args.embedding_dim,  # Dimension of the embeddings
    },
    optimizer='Adam',  # Optimizer to use
    optimizer_kwargs={
        'lr': 0.001,  # Learning rate
    },
    loss='MarginRankingLoss',  # Loss function to use
    loss_kwargs={
        'margin': 1.0  # Margin for the ranking loss
    },
    training_kwargs={
        'num_epochs': 100,  # Number of epochs for training
        'batch_size': 256,  # Batch size for training
    },
    #negative_sampler='basic',  # Negative sampler
    #negative_sampler='bernoulli',  # Negative sampler
    #negative_sampler_kwargs = {
    #    'num_negs_per_pos': 1,   # Number of negative samples generated per positive sample
    #    'filtered': True,        # Whether to filter out negatives that are actually positive triples
    #    'filterer':'python-set',
    #    #'filterer': 'bloom',     # Type of filterer to use for filtering, here using a Bloom filter
    #    #'filterer_kwargs': dict(error_rate=0.0001),  # Additional parameters for the filterer; here, setting an error rate for the Bloom filter
    #},
    negative_sampler=negative_sampler,
    evaluator='rankbased',  # Evaluator to use for link prediction
    evaluation_kwargs={
        'batch_size': 256,  # Batch size for evaluation
    },
    device=device
)


# Extract and print link prediction evaluation resultsö
results_metric = result.metric_results
print(f"Mean Rank: {results_metric.get_metric('mean_rank')}")
print(f"Mean Reciprocal Rank (MRR): {results_metric.get_metric('mean_reciprocal_rank')}")
print(f"Hits@1: {results_metric.get_metric('hits_at_1')}")
print(f"Hits@3: {results_metric.get_metric('hits_at_3')}")
print(f"Hits@10: {results_metric.get_metric('hits_at_10')}")



# Evaluate the model
model = result.model.to(device)
result.plot_losses()
evaluator = RankBasedEvaluator()
results = evaluator.evaluate(
    model=model,
    mapped_triples=testing.mapped_triples,
    additional_filter_triples=[training.mapped_triples],
)

results_df = results.to_df()
#print(results_df)

# Score all triples in the test set
test_triples = testing.mapped_triples.to(device)
test_scores = model.score_hrt(test_triples).tolist()

# Create a DataFrame to display the scores
df_results = pd.DataFrame({
    'Triple': test_triples.tolist(),
    'Model Score': test_scores,
})

# Display the results
print(df_results)

# Optionally, you can sort the results by score if you want to see the most confident predictions first
df_results_sorted = df_results.sort_values(by='Model Score', ascending=False)
print(df_results_sorted)

# Save the model's state dictionary
torch.save(model.state_dict(), args.save_model_path)

        
#Matching the results

# Step 1: Create a reverse mapping from entity_id to CUI
id_to_entity = {idx: entity for entity, idx in combined_factory.entity_to_id.items()}

# Step 2: Map the test triples back to CUIs
# Extract head, relation, and tail IDs from test triples
head_ids = [triple[0] for triple in df_results['Triple']]
tail_ids = [triple[2] for triple in df_results['Triple']]

# Step 3: Use the reverse mapping to get the CUIs
df_results['SUBJECT_CUI'] = [id_to_entity[head_id] for head_id in head_ids]
df_results['OBJECT_CUI'] = [id_to_entity[tail_id] for tail_id in tail_ids]

# Step 4: Display the updated DataFrame with the CUI values
df_results_with_cuis = df_results[['SUBJECT_CUI', 'Triple', 'OBJECT_CUI', 'Model Score']]

# Print the updated DataFrame
print(df_results_with_cuis)

# Optionally, you can sort the DataFrame if needed
df_results_sorted_with_cuis = df_results_with_cuis.sort_values(by='Model Score', ascending=False)
print(df_results_sorted_with_cuis)

# Load the Excel files
excel_df = pd.read_excel('/home/ubuntu/thesis_project/repoDB_drugcui.xlsx')  # Load the second Excel file


csv_df = df_results_sorted_with_cuis

# Create empty columns for SUBJECT_NAME and OBJECT_NAME in the CSV dataframe
csv_df['SUBJECT_NAME'] = ''
csv_df['OBJECT_NAME'] = ''

# Function to find the first occurrence of CUI in the Excel data
def find_first_occurrence(cui, cui_type):
    
    # If not found, search in the second Excel file
    row = excel_df.loc[(excel_df['drug_cui'] == cui) | (excel_df['ind_id'] == cui)]
    if not row.empty:
        if cui in row['drug_cui'].values:
            return row.loc[row['drug_cui'] == cui, 'drug_name'].iloc[0]
        else:
            return row.loc[row['ind_id'] == cui, 'ind_name'].iloc[0]
    
    # If not found in either file
    return None

# Iterate over the rows in the CSV DataFrame
for index, row in csv_df.iterrows():
    # Find the first occurrence of SUBJECT_CUI
    subject_name = find_first_occurrence(row['SUBJECT_CUI'], 'subject')
    csv_df.at[index, 'SUBJECT_NAME'] = subject_name

    # Find the first occurrence of OBJECT_CUI
    object_name = find_first_occurrence(row['OBJECT_CUI'], 'object')
    csv_df.at[index, 'OBJECT_NAME'] = object_name

# Define the desired column order
new_order = ['Triple', 'Model Score', 'SUBJECT_CUI', 'SUBJECT_NAME', 'OBJECT_CUI', 'OBJECT_NAME']

# Reorder the DataFrame columns
# Include only the columns that exist in the DataFrame
csv_df = csv_df[[col for col in new_order if col in csv_df.columns]]

# Display the DataFrame to check the new order
print(csv_df)

# Save the final dataframe to a new CSV file if needed
csv_df.to_csv(args.save_result_path, index=False)


