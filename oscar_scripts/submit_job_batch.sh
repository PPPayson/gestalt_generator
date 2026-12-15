#!/bin/bash
#SBATCH -J Data_Generate
#SBATCH -N 1-1
#SBATCH -n 4
#SBATCH -t 96:00:00
#SBATCH --mem=5G
#SBATCH -p batch
#SBATCH --comment="aria"

sh $1
