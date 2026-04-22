#######################
# This code was directly adapted from the original code of Sanchez Medina et al. (2022) for the purpose of this project.
# Reference:
#    - @Article{D1DD00037C,
#       author ="Sanchez Medina, Edgar Ivan and Linke, Steffen and Stoll, Martin and Sundmacher, Kai",
#       title  ="Graph neural networks for the prediction of infinite dilution activity coefficients",
#       journal  ="Digital Discovery",
#       year  ="2022",
#       volume  ="1",
#       issue  ="3",
#       pages  ="216-225",
#       publisher  ="RSC",
#       doi  ="10.1039/D1DD00037C",
#       url  ="http://dx.doi.org/10.1039/D1DD00037C"}
#   - GitHub: https://github.com/edgarsmdn/GNN_IAC
#######################

from rdkit import Chem
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

possible_atoms = ['C', 'N', 'O', 'F', 'Si', 'P', 'S', 'Cl', 'Br', 'I']
possible_hybridization = [Chem.rdchem.HybridizationType.SP, 
                          Chem.rdchem.HybridizationType.SP2,
                          Chem.rdchem.HybridizationType.SP3]

possible_num_bonds = [1,2,3,4]
possible_formal_charge = [0,1,-1]
possible_num_Hs  = [0,1,2,3]

def one_of_k_encoding(x, allowable_list):
    if x not in allowable_list:
        raise ValueError(f"Input {x} is not in allowable list{allowable_list}.")
    return list(map(lambda s: x == s, allowable_list))

##########################
# --- Atom features --- #
##########################
def atom_features(atom):
    """
    Map an RDKit atom into a feature vector.
    The features are one-hot encoding of the following:
    - Atom type (C, N, O, F, Si, P, S, Cl, Br, I)
    - Whether the atom is in a ring
    - Whether the atom is aromatic
    - Hybridization (SP, SP2, SP3)
    - Number of bonds (1, 2, 3, 4)
    - Formal charge (0, 1, -1)
    - Number of Hs (0, 1, 2, 3)
    """
    Symbol       = atom.GetSymbol()
    
    # Features
    Type_atom     = one_of_k_encoding(Symbol, possible_atoms)
    Ring_atom     = [atom.IsInRing()]
    Aromaticity   = [atom.GetIsAromatic()]
    Hybridization = one_of_k_encoding(atom.GetHybridization(), possible_hybridization)
    Bonds_atom    = one_of_k_encoding(len(atom.GetNeighbors()), possible_num_bonds)
    Formal_charge = one_of_k_encoding(atom.GetFormalCharge(), possible_formal_charge)
    num_Hs        = one_of_k_encoding(atom.GetTotalNumHs(), possible_num_Hs)
    
    # Merge features in a list
    results = Type_atom + Ring_atom + Aromaticity + Hybridization + \
        Bonds_atom + Formal_charge + num_Hs
    
    return np.array(results).astype(np.float32)

#########################
# --- Bond features --- #
#########################
def get_bond_pair(mol):
    bonds = mol.GetBonds()
    res = [[], []]
    for bond in bonds:
        res[0] += [bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()]
        res[1] += [bond.GetEndAtomIdx(), bond.GetBeginAtomIdx()]
    return res

def bond_features(bond):
    """
    Get bond features
    """
    bt = bond.GetBondType()
    
    # Features
    bond_feats = [
        bt == Chem.rdchem.BondType.SINGLE, bt == Chem.rdchem.BondType.DOUBLE,
        bt == Chem.rdchem.BondType.TRIPLE, bt == Chem.rdchem.BondType.AROMATIC,
        bond.GetIsConjugated(),
        bond.IsInRing()]
    return np.array(bond_feats).astype(np.float32)

###################################
# --- Molecule to torch graph --- #
###################################
def mol2torchdata(df, mol_column, targets, y_scaler=None):
    '''
    Takes a molecule and return a graph
    '''
    graphs=[]
    mols = df[mol_column].to_list()
    ys   = df[targets[0]] if len(targets) == 1 else df[targets].values.tolist()

    for mol, y in zip(mols, ys):
        try:
            atoms  = mol.GetAtoms()
            bonds  = mol.GetBonds()
            
            # Information on nodes
            node_f = [atom_features(atom) for atom in atoms]
            
            # Information on edges
            edge_index = get_bond_pair(mol)
            edge_attr  = []
            
            for bond in bonds:
                edge_attr.append(bond_features(bond))
                edge_attr.append(bond_features(bond))
            
            # Store all information in a graph
            nodes_info = torch.tensor(node_f, dtype=torch.float)
            edges_indx = torch.tensor(edge_index, dtype=torch.long)
            edges_info = torch.tensor(edge_attr, dtype=torch.float)
            
            
            graph = Data(x=nodes_info, edge_index=edges_indx, edge_attr=edges_info)
            
            if y_scaler != None:
                y = np.array(y).reshape(-1,1)
                y = y_scaler.transform(y).astype(np.float32)
                graph.y = torch.tensor(y[0], dtype=torch.float)
            else:
                #y = y.astype(np.float32)
                graph.y = torch.tensor(y, dtype=torch.float).reshape(1, -1)
        except Exception as e:
            print(f"Error processing molecule: {e}")
            continue
        
        graphs.append(graph)
    
    return graphs

######################
# --- Dataloader --- #
######################
def make_dataloader(
    dataset: pd.DataFrame, 
    mol_column: str, 
    targets: list, 
    batch_size: int = 32, 
    shuffle: bool = True
):
    """ 
    Creates a PyTorch Geometric DataLoader from a dataset.
    
    Args:
        dataset: A pandas DataFrame containing the data.
        mol_column: The name of the column containing RDKit Mol objects.
        targets: A list of target property names to be predicted.
        batch_size: The number of samples per batch.
        shuffle: Whether to shuffle the data at every epoch.
    
    Returns:
        A PyTorch Geometric DataLoader.
    """
    graphs = mol2torchdata(dataset, mol_column=mol_column, targets=targets)
    dataloader = DataLoader(graphs, batch_size=batch_size, shuffle=shuffle)
    return dataloader

##########################
# --- Count features --- #
##########################
def n_atom_features():
    atom = Chem.MolFromSmiles('CC').GetAtomWithIdx(0)
    return len(atom_features(atom))


def n_bond_features():
    bond = Chem.MolFromSmiles('CC').GetBondWithIdx(0)
    return len(bond_features(bond))