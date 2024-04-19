import sys
import pprint
import os
from os import listdir
from os.path import isfile, join
import subprocess

script_dir = os.path.dirname(os.path.abspath(__file__))

def test(checker):
    if subprocess.call("python3 " + checker + " " + os.path.join(script_dir, "boms"),
                        stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL, shell=True) == 0:
        with open(os.path.join(script_dir, "expected"), "r") as file_expected:
            with open(os.path.join(os.path.dirname(os.path.abspath(checker)), "l_conda.vars_package.log"), "r") as file_result:
                    excepted_list = []
                    result_list = []
                    for line_expected in file_expected.readlines()[1:]:
                        excepted_list.append(line_expected)
                    for line_result in file_result.readlines()[1:]:
                        result_list.append(line_result)
                    if not excepted_list == result_list:
                        exit(1)
    else:
        exit(1)
        
if len(sys.argv) < 2:
    exit(1)

checker = sys.argv[1]
test(checker)
