import sys
import pprint
import os
from os import listdir
from os.path import isfile, join
import subprocess

script_dir = os.path.dirname(os.path.abspath(__file__))

def test(checker):
    if subprocess.call("python3 " + checker + " " + os.path.join(script_dir, "boms"),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL, shell=True) == 1:
        exit(0)
    else:
        exit(1)
        
if len(sys.argv) < 2:
    exit(1)

checker = sys.argv[1]
test(checker)
