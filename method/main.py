#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 29 11:25:08 2024

@author: betulerkantarci
"""

import subprocess

# Define different configurations
configurations = [
    {
        "model": "TransE",
        "embedding_dim": 50,
        "save_model_path": "/home/ubuntu/thesis_project/TransE/frequency50/embedding50/transE_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransE/frequency50/embedding50/transE_result.csv"
    },
    {
        "model": "TransE",
        "embedding_dim": 100,
        "save_model_path": "/home/ubuntu/thesis_project/TransE/frequency50/embedding100/transE_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransE/frequency50/embedding100/transE_result.csv"
    },
    {
        "model": "TransE",
        "embedding_dim": 200,
        "save_model_path": "/home/ubuntu/thesis_project/TransE/frequency50/embedding200/transE_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransE/frequency50/embedding200/transE_result.csv"
    },
    
    {
        "model": "TransD",
        "embedding_dim": 50,
        "save_model_path": "/home/ubuntu/thesis_project/TransD/frequency50/embedding50/transD_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransD/frequency50/embedding50/transD_result.csv"
    },
    {
        "model": "TransD",
        "embedding_dim": 100,
        "save_model_path": "/home/ubuntu/thesis_project/TransD/frequency50/embedding100/transD_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransD/frequency50/embedding100/transD_result.csv"
    },
    {
        "model": "TransD",
        "embedding_dim": 200,
        "save_model_path": "/home/ubuntu/thesis_project/TransD/frequency50/embedding200/transD_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransD/frequency50/embedding200/transD_result.csv"
    },
    
    {
        "model": "TransF",
        "embedding_dim": 50,
        "save_model_path": "/home/ubuntu/thesis_project/TransF/frequency50/embedding50/transF_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransF/frequency50/embedding50/transF_result.csv"
    },
    {
        "model": "TransF",
        "embedding_dim": 100,
        "save_model_path": "/home/ubuntu/thesis_project/TransF/frequency50/embedding100/transF_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransF/frequency50/embedding100/transF_result.csv"
    },
    {
        "model": "TransF",
        "embedding_dim": 200,
        "save_model_path": "/home/ubuntu/thesis_project/TransF/frequency50/embedding200/transF_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransF/frequency50/embedding200/transF_result.csv"
    },
    
    {
        "model": "TransH",
        "embedding_dim": 50,
        "save_model_path": "/home/ubuntu/thesis_project/TransH/frequency50/embedding50/transH_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransH/frequency50/embedding50/transH_result.csv"
    },
    {
        "model": "TransH",
        "embedding_dim": 100,
        "save_model_path": "/home/ubuntu/thesis_project/TransH/frequency50/embedding100/transH_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransH/frequency50/embedding100/transH_result.csv"
    },
    {
        "model": "TransH",
        "embedding_dim": 200,
        "save_model_path": "/home/ubuntu/thesis_project/TransH/frequency50/embedding200/transH_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransH/frequency50/embedding200/transH_result.csv"
    },
    
    {
        "model": "TransR",
        "embedding_dim": 50,
        "save_model_path": "/home/ubuntu/thesis_project/TransR/frequency50/embedding50/transR_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransR/frequency50/embedding50/transR_result.csv"
    },
    {
        "model": "TransR",
        "embedding_dim": 100,
        "save_model_path": "/home/ubuntu/thesis_project/TransR/frequency50/embedding100/transR_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransR/frequency50/embedding100/transR_result.csv"
    },
    {
        "model": "TransR",
        "embedding_dim": 200,
        "save_model_path": "/home/ubuntu/thesis_project/TransR/frequency50/embedding200/transR_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/TransR/frequency50/embedding200/transR_result.csv"
    },
    
    {
        "model": "Proj-E",
        "embedding_dim": 50,
        "save_model_path": "/home/ubuntu/thesis_project/ProjE/frequency50/embedding50/projE_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/ProjE/frequency50/embedding50/projE_result.csv"
    },
    {
        "model": "Proj-E",
        "embedding_dim": 100,
        "save_model_path": "/home/ubuntu/thesis_project/ProjE/frequency50/embedding100/projE_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/ProjE/frequency50/embedding100/projE_result.csv"
    },
    {
        "model": "Proj-E",
        "embedding_dim": 200,
        "save_model_path": "/home/ubuntu/thesis_project/ProjE/frequency50/embedding200/projE_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/ProjE/frequency50/embedding200/projE_result.csv"
    },
    
    {
        "model": "Rescal",
        "embedding_dim": 50,
        "save_model_path": "/home/ubuntu/thesis_project/Rescal/frequency50/embedding50/rescal_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/Rescal/frequency50/embedding50/rescal_result.csv"
    },
    {
        "model": "Rescal",
        "embedding_dim": 100,
        "save_model_path": "/home/ubuntu/thesis_project/Rescal/frequency50/embedding100/rescal_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/Rescal/frequency50/embedding100/rescal_result.csv"
    },
    {
        "model": "Rescal",
        "embedding_dim": 200,
        "save_model_path": "/home/ubuntu/thesis_project/Rescal/frequency50/embedding200/rescal_model.pt",
        "save_result_path": "/home/ubuntu/thesis_project/Rescal/frequency50/embedding200/rescal_result.csv"
    },


    
    # Add more configurations as needed
]

# Run each configuration in sequence
for config in configurations:
    subprocess.run([
        "python", "trans.py",  # Name of the script to run
        "--model", config["model"],
        "--embedding_dim", str(config["embedding_dim"]),
        "--save_model_path", config["save_model_path"],
        "--save_result_path", config["save_result_path"]
    ])
