#!/bin/bash

# Get the current working directory
SCRIPT_DIR=$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

# xml
XMLMainOneCCLvars="$SCRIPT_DIR/xml/group__OneCCLvars.xml"
XMLExpOneCCLvars="$SCRIPT_DIR/xml/group__ExpOneCCLvars.xml"
# man
MANMainOneCCLvars="$SCRIPT_DIR/man3/OneCCLvars.3"
MANExpOneCCLvars="$SCRIPT_DIR/man3/ExpOneCCLvars.3"
MANOneCCLvars="$SCRIPT_DIR/man3/OneCCL.3"
# MD
MDmain="$SCRIPT_DIR/main.md"
MDexp="$SCRIPT_DIR/exp.md"
MDdoc="$SCRIPT_DIR/OneCCL.md"

# Set default values for options
REMOVE_FILES=1

check_file_exists() {
  if [ ! -f "$1" ]; then
    echo "Error: $1 not found." >&2
    exit 1
  fi
}

# Define a function to print help message
print_help() {
  echo "Description: This script extracts information from two XML files, converts it to Markdown format, and combines it into"
  echo "             a single documentation file. It also combines two man files into one. By default, the intermediate Markdown"
  echo "             files and XML folder are deleted after processing, but you can use the -r option to keep them."
  echo ""
  echo "Usage: merge_docs.sh [-r 0|1] [-h]"
  echo "       -r: remove intermediate files (0: don't remove, 1: remove, default: 1)"
  echo "       -h: print this help message"
  echo ""
}

# Parse command-line options
while getopts ":r:h" opt; do
  case $opt in
    r)
      REMOVE_FILES=$OPTARG
      ;;
    h)
      print_help
      exit 0
      ;;
    \?)
      echo "Invalid option: -$OPTARG" >&2
      exit 1
      ;;
    :)
      echo "Option -$OPTARG requires an argument." >&2
      exit 1
      ;;
  esac
done

# Define a function to extract relevant information from an XML file and save it in a Markdown file
extract_xml_info() {
  # Extract the compound name and use it as a header
  sed -n -e 's/^.*<compoundname>\([^<]*\)<\/compoundname>.*$/# \1/p' \
    -e 's/^.*<definition>constexpr const char\* \([^<]*\)<\/definition>.*$/\n## \1\n/p' \
    -e 's/^.*<para>\(.*\)<\/para>/\n\1/p' "$1" > "$2"
}

# Combine two man files into one
check_file_exists "$MANMainOneCCLvars"
check_file_exists "$MANExpOneCCLvars"
cat "$MANMainOneCCLvars" "$MANExpOneCCLvars" > "$MANOneCCLvars"

# Extract information from two XML files and save them in two Markdown files
check_file_exists "$XMLMainOneCCLvars"
check_file_exists "$XMLExpOneCCLvars"
extract_xml_info "$XMLMainOneCCLvars" "$MDmain"
extract_xml_info "$XMLExpOneCCLvars" "$MDexp"

# Combine the two Markdown files into one
check_file_exists "$MDmain"
check_file_exists "$MDexp"
cat "$MDmain" "$MDexp" > "$MDdoc"

# Remove intermediate files if specified
if [ "$REMOVE_FILES" -eq 1 ]; then
  rm -f "$MANMainOneCCLvars" "$MANExpOneCCLvars"
  rm -f "$MDmain" "$MDexp"
  rm -rf "$SCRIPT_DIR/xml"
fi

# Remove type declarations and leave only names of environment variables
# Synopsis:
sed -Ei 's/constexpr const char \* \\fB([A-Z_]+)\\fP( = \x27[A-Z_]+\x27)?/\\fB\1\\fP/' $MANOneCCLvars
# Variable documentation
sed -Ei 's/constexpr const char\* ([A-Z_]+)( = \x27[A-Z_]+\x27)?\\fC \[constexpr\]\\fP/\1/' $MANOneCCLvars
