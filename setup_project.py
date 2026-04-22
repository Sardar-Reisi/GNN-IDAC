import sys
from pathlib import Path


def setup_project():
    """
    Add the project root (phase_i) to sys.path to enable imports from src directory.
    This function should be called at the beginning of any script in this project.
    """
    # Find the project root directory (phase_i) based on the location of this file
    # Handle both direct execution and execution from subdirectories
    project_root = Path(__file__).parent.resolve()
    
    # Add project root to sys.path if not already present
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)
    
    # Change working directory to project root for relative paths to work correctly
    import os
    os.chdir(project_root)
    
    return project_root


if __name__ == "__main__":
    root = setup_project()
    print(f"Project root set to: {root}")
    print(f"Python path updated. sys.path[0]: {sys.path[0]}")
