# Derived from FastVideo under Apache License 2.0.

import os


def main_print(content):
    if int(os.environ["LOCAL_RANK"]) <= 0:
        print(content)
