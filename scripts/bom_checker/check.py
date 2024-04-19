import sys
import pprint
import re
import os
from os import listdir
from os.path import isfile, join
import shutil

exclude_list_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exclude_list")
original_stdout = sys.stdout # Save a reference to the original standard output

class Dir:
    def __init__(self, name):
        self.name = name
        self.files = []
        self.subdirs = []

def tree(path, bom_list):
    def replace_tags(bom_line):
        with open(os.path.join(path,"tags",tag), "r") as file:
            for line in file.readlines():
                line.replace("\\", '/')
                kv_line = re.search(r"^([^=\s]*)\s*=\s*(.*)$", line)
                s1 = kv_line.group(1)
                s2 = kv_line.group(2)
                bom_line = bom_line.replace("<" + s1 + ">",s2)
        return bom_line

    def parse_lines():
        for file_name in bom_list:
            if not file_name.find("bom_list", 0, len(file_name)) != -1:
                with open(os.path.join(path, file_name), "r") as file:
                    for bom_line in file.readlines():
                        if "<" in bom_line:
                            new_line = replace_tags(bom_line)
                            add_to_tree(new_line.split("\t")[1], root_dir)

    def add_to_tree(line, dir):
        if "N/A" in line:
            line = line.replace("<N/A>", "").replace("N/A", "")
        if line == "":
            return
        if line[0] == '/':
            line = line[1:]
        if not '/' in line:
            dir.files.append(line)
            return
        else:
            directory = line.split("/")[0]
            line = line[len(directory)+1:]
            for d in dir.subdirs:
                if directory == d.name:
                    add_to_tree(line, d)
                    return
            dir.subdirs.append(Dir(directory))
            add_to_tree(line, dir.subdirs[-1])



    def print_tree(dir, level):
        tabs = "|"
        if level > 0:
            i = 0
            while i < level:
                tabs += "   |"
                i += 1
        print(tabs[:-4] + "---" + dir.name + "/")
        for d in dir.subdirs:
            print_tree(d, level + 1)
        for f in dir.files:
            print(tabs + "---" + f)
        print(tabs[0:-4])

    if os.path.exists(os.path.join(path, "tags")):
        for tag in listdir(os.path.join(path, "tags")):
            with open(tag.split("/")[-1]+'_package.log', 'w') as log:
                sys.stdout = log # Change the standard output to the file we created.
                log_title("Print tree for " + tag.split("/")[-1])
                root_dir = Dir(".")
                parse_lines()
                print_tree(root_dir, 0)
                sys.stdout = original_stdout # Reset the standard output to its original value


def log_title(name):
    print("__________________________________________")
    print("\t" + name)
    print("__________________________________________")

def parse_dir(path, exclude_list):
    file_list = []
    with open(exclude_list_path, "r") as file:
        for line in file.read().splitlines():
            exclude_list.append(line)
    for f in listdir(path):
        if re.match(r".*\.txt", f) and not f in exclude_list:
            file_list.append(f)
    return file_list

def check_boms(path, file_exists):
    def check_file_exist_in_list():
        error = 0
        for file_name in bom_files:
            if re.match(r".*bom_lists\.txt", file_name):
                with open(os.path.join(path, file_name), "r") as file:
                    for bom_line in file.readlines():
                        bom_name_parsed = re.search(r"[a-zA-Z_]+\.txt", bom_line)
                        if bom_name_parsed:
                            bom_lists.append(bom_name_parsed.group(0))
                            if not bom_name_parsed.group(0) in bom_files and not file_name in exclude_list:
                                print(bom_name_parsed.group(0) + " - can't find bom file")
                                error += 1
            elif re.match(r".*bom_list\.txt", file_name):
                with open(os.path.join(path, file_name), "r") as file:
                    for bom_line in file.read().splitlines():
                        if not bom_line in bom_files and not bom_line in exclude_list:
                            print(bom_line + " - can't find bom file")
                            error += 1
        return error

    def check_lists_in_bom_lists():
        error = 0
        for file_name in bom_files:
            if file_name.find("bom_list.txt", 0, len(file_name)) != -1:
                if not file_name in bom_lists and not file_name in exclude_list:
                    print(file_name + " - don't have a parent bom")
                    error += 1
        return error

    def check_tabs_and_duplicated():
        error = 0
        for file_name in bom_files:
            tabs = 0
            with open(os.path.join(path, file_name), "r") as file:
                    for bom_line in file.read().splitlines():
                        if bom_line.count("\t") and tabs == 0:
                            tabs = bom_line.count("\t")
                        elif bom_line.count("\t") and not bom_line.count("\t") == tabs:
                            print(file_name + "- problem with tabs")
                            error += 1
                            break
                        error += check_duplicates(file_name, bom_line)
                        if not "bom_lists" in file_name and check_links(bom_line):
                            print("In " + file_name + " find problem with links")
                            error += 1
        return error

    def check_duplicates(bom, line):
        error = 0
        duplicates = -1
        with open(os.path.join(path, bom), "r") as file:
            for cheking_line in file.read().splitlines():
                if cheking_line == line:
                    duplicates += 1
        if duplicates:
            print(bom + " have duplicates")
            error += 1
        return error

    def check_links(line):
        if re.match(r"^<N/A>", line) and ("<installroot>" in line or not "<installdir>" in line):
            return 1
        if re.match(r"^<deliverydir>", line) and not("<installroot>" in line or "<ccl_root>" in line):
            return 1
        return 0

    def check_file_exist_in_buildspace():
        error = 0
        files_for_check = []
        for file_name in bom_files:
            if not "bom_list" in file_name:
                with open(os.path.join(path, file_name), "r") as file:
                    for bom_line in file.read().splitlines():
                        if not "<N/A>" in bom_line and "<installroot>" in bom_line and not "#" in bom_line[:1]:
                            if "l_" in file_name:
                                files_for_check.append(bom_line.split("\t")[-1].replace("<installroot>",os.path.join(path,"../_package/eng/")))
        for file_path in files_for_check:
            if not os.path.exists(file_path):
                print(file_path.replace("/","\\") + " don't exists")
                error += 1
        return error

    error = 0
    bom_lists = []
    exclude_list = []
    bom_files = parse_dir(path, exclude_list)
    log_title("Checking lists")
    error += check_file_exist_in_list()
    error += check_lists_in_bom_lists()
    log_title("Checking lines")
    error += check_tabs_and_duplicated()
    if check_files:
        error += check_file_exist_in_buildspace()
    tree_files_oneapi, tree_files = [], []
    for elm in bom_files:
        if "oneapi" in elm:
            tree_files_oneapi.append(elm)
        else:
            tree_files.append(elm)
    if not error:
        if tree_files:
            tree(path, tree_files)
        if tree_files_oneapi:
            tree(path, tree_files_oneapi)
    return error

def help_msg():
    print("Help: check.py [Paths to boms..] [-check-files]")
    print("\t-check-files option - To check for the presence of files mentioned in boms after building the product. ")
    print("\t-help - To display this message.")
    print("\t[Paths it boms] - Space separated lines are used as paths to bom files dir.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        help_msg()
        sys.exit(1)

    error = 0
    check_files = 0
    bom_paths = []
    for arg in sys.argv[1:]:
        if "-help" in arg:
            help_msg()
            exit(1)
        elif "-check-files" in arg:
            check_files = 1
        else:
            bom_paths.append(arg)

    for path in bom_paths:
        print("Checking " + path)
        error += check_boms(path, check_files)
    if error:
        print (str(error) + " Error(s)")
    else:
        print ("No Errors")
    exit(not not error)
