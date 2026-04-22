import sys
from pathlib import Path

# Setup project path to enable imports from src
sys.path.insert(0, str(Path(__file__).parent.resolve()))

import pandas as pd 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle

from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

from src.mol2graph import make_dataloader

data_Path = Path('./data/dataset_to_train.csv')

if __name__ == "__main__":
    # Load data and create rdkit.Chem.Mol objects
    df = pd.read_csv(data_Path, usecols=['solute_SMILES', 'solvent_SMILES', 'T_K', 'ln_IDAC_exp'])
    df.insert(1, 'solute', df['solute_SMILES'].map(lambda x: Chem.MolFromSmiles(x)))
    df.insert(3, 'solvent', df['solvent_SMILES'].map(lambda x: Chem.MolFromSmiles(x)))

    # Split data into train, validation, and test sets
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    # Standardize the temperature feature
    scaler = StandardScaler()
    train_df['T_K'] = scaler.fit_transform(train_df[['T_K']])
    val_df['T_K'] = scaler.transform(val_df[['T_K']])
    test_df['T_K'] = scaler.transform(test_df[['T_K']])

    # save the scaler for later use
    scaler_dir = Path('./scaler')
    scaler_dir.mkdir(exist_ok=True)
    with open(scaler_dir / 'T_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)

    # make dataloaders
    train_loader_solute, train_loader_solvent = make_dataloader(train_df, 'solute', ['ln_IDAC_exp', 'T_K'], batch_size=32, shuffle=False), \
                                                make_dataloader(train_df, 'solvent', ['ln_IDAC_exp', 'T_K'], batch_size=32, shuffle=False)

    val_loader_solute, val_loader_solvent = make_dataloader(val_df, 'solute', ['ln_IDAC_exp', 'T_K'], batch_size=32, shuffle=False), \
                                            make_dataloader(val_df, 'solvent', ['ln_IDAC_exp', 'T_K'], batch_size=32, shuffle=False)

    test_loader_solute, test_loader_solvent = make_dataloader(test_df, 'solute', ['ln_IDAC_exp', 'T_K'], batch_size=32, shuffle=False), \
                                            make_dataloader(test_df, 'solvent', ['ln_IDAC_exp', 'T_K'], batch_size=32, shuffle=False)


    # save dataloaders
    dataloader_dir = Path('./data/dataloaders')
    dataloader_dir.mkdir(exist_ok=True)
    with open(dataloader_dir / 'train_loader_solute.pkl', 'wb') as f:
        pickle.dump(train_loader_solute, f)
    with open(dataloader_dir / 'train_loader_solvent.pkl', 'wb') as f:
        pickle.dump(train_loader_solvent, f)
    with open(dataloader_dir / 'val_loader_solute.pkl', 'wb') as f:
        pickle.dump(val_loader_solute, f)
    with open(dataloader_dir / 'val_loader_solvent.pkl', 'wb') as f:
        pickle.dump(val_loader_solvent, f)
    with open(dataloader_dir / 'test_loader_solute.pkl', 'wb') as f:
        pickle.dump(test_loader_solute, f)
    with open(dataloader_dir / 'test_loader_solvent.pkl', 'wb') as f:
        pickle.dump(test_loader_solvent, f)

    print(f"Dataloaders created and saved successfully in {dataloader_dir}.")