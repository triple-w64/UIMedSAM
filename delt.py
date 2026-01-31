import os

def delete_zone_identifier_files(root_dir):
    """
    Recursively deletes all files named 'Zone.Identifier' in the given directory
    and its subdirectories.
    """
    target_filename = "Zone.Identifier"
    deleted_count = 0

    if not os.path.exists(root_dir):
        print(f"Directory not found: {root_dir}")
        return

    print(f"Scanning {root_dir} for {target_filename} files...")

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for filename in filenames:
            # Check for exact match or sometimes they appear as Zone.Identifier:$DATA
            # usually on WSL/Windows mounts, they appear as separate files named exactly Zone.Identifier
            if filename == target_filename or filename.endswith(target_filename):
                file_path = os.path.join(dirpath, filename)
                try:
                    os.remove(file_path)
                    print(f"Deleted: {file_path}")
                    deleted_count += 1
                except OSError as e:
                    print(f"Error deleting {file_path}: {e}")

    print(f"Operation complete. Total files deleted: {deleted_count}")

if __name__ == "__main__":
    # Replace this path with the folder you want to clean
    target_directory = "dataset" 
    delete_zone_identifier_files(target_directory)