#!/bin/bash
set -e
gdown "1zlxldMigL__0gnQnVU_MUnHRoKFBLFYp" -O selector_model.zip
unzip -o selector_model.zip
gdown "1rE0WT71osgJz3PoRAvaBot7nw_w2hM7K" -O qa_model.zip
unzip -o qa_model.zip