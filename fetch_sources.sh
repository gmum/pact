#!/bin/sh
set -e
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "${PACT_SOURCES:=$here/../pact-sources}" && cd "$PACT_SOURCES"
lp=https://raw.githubusercontent.com/THGLab/LP-PDBBind/cc363f80a6a696d562f290a87aa20173e60f6c52/dataset
gems=https://raw.githubusercontent.com/camlab-ethz/GEMS/4cc2e76b9e3559bc57d452999ad258b8a8ccaf23/PDBbind_data
for f in LP_PDBBind.csv BDB2020+.tgz EGFR.tgz mpro.tgz; do curl -fsSLo "$f" "$lp/$f"; done
curl -fsSLo PDBbind_data_split_cleansplit.json "$gems/PDBbind_data_split_cleansplit.json"
for k in 0 1 2 3 4; do
  curl -fsSLo "PDBbind_cleansplit_train_val_split_f$k.json" "$gems/PDBbind_cleansplit_train_val_split_f$k.json"
done
curl -fsSLo mmp.zip https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6641919/supplementaryFiles
unzip -oq mmp.zip ao7b01194_si_002.zip && rm mmp.zip
for f in BDB2020+ EGFR mpro; do tar xzf "$f.tgz"; done
echo "sources in $PACT_SOURCES"
