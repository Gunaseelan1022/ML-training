from ase.db import connect
from ase.io import read
import pandas as pd
import os

excel = r"C:\Users\Guna\Desktop\SchNET\UID&BANDGAP.xlsx"
cif_folder = r"C:\Users\Guna\Desktop\SchNET\NEWtrain_CIF"
db_path = r"C:\Users\Guna\Desktop\SchNET\materials.db"

df = pd.read_excel(excel)

if os.path.exists(db_path) and db_path.endswith(".db"):
    os.remove(db_path)

db = connect(db_path)

saved = 0
skipped = 0

for i, row in df.iterrows():

    uid = str(row["C2DB UID"]).strip()
    band_gap = row["Band gap (PBE) [eV]"]

    cif_path = os.path.join(cif_folder, uid + ".cif")

    if not os.path.exists(cif_path):
        print("Missing CIF:", uid)
        skipped += 1
        continue

    if pd.isna(band_gap):
        print("No gap:", uid)
        skipped += 1
        continue

    try:

        atoms = read(cif_path)

        db.write(
            atoms,
            data={"band_gap": float(band_gap)},
            uid=uid
        )

        saved += 1

    except Exception as e:

        print("Error:", uid, e)
        skipped += 1

print("Saved:", saved)
print("Skipped:", skipped)