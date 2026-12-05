import os

# torch and numpy ship different OpenMP runtimes on Windows conda; harmless for these tests
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
