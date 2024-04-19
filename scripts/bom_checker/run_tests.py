import sys
import pprint
import os
from os import listdir
from os.path import isfile, join
import subprocess

script_dir = os.path.dirname(os.path.abspath(__file__))
tests_dir = os.path.join(script_dir, "tests")

def run_test():
    error = 0
    test_list = listdir(tests_dir)
    for test in test_list:
        if subprocess.call("python3 " + os.path.join(tests_dir,test,"test.py ") + os.path.join(script_dir,"check.py"), shell=True):
            print("Test " + test + " failed")
            error = 1
        else:
            print("Test " + test + " passed")
    exit(error)

run_test()
