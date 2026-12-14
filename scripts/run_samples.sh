#!/usr/bin/env bash
# Generates the two required sample runs into samples/ (needs a populated .env).
set -e
python -m scout.cli "Data Analyst, Bangalore" --out samples/01_clear_data_analyst_bangalore
python -m scout.cli "Engineer, Texas" --answers "Software engineer" "Dallas-Fort Worth area" --out samples/02_ambiguous_engineer_texas
