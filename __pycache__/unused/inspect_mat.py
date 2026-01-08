# inspect_mat.py
import sys
import scipy.io
import numpy as np

def inspect(path):
    print("Inspecting:", path)
    try:
        mat = scipy.io.loadmat(path)
        keys = [k for k in mat.keys() if not k.startswith('__')]
        print("Keys found (scipy):", keys)
        for k in keys:
            v = mat[k]
            try:
                print(k, "->", type(v), getattr(v, 'shape', None))
            except Exception:
                print(k, "-> cannot show shape")
    except NotImplementedError:
        # v7.3 fallback
        import h5py
        with h5py.File(path, 'r') as f:
            print("HDF5 keys:")
            def show(name, obj):
                import numpy as np
                try:
                    if hasattr(obj, 'shape'):
                        print(name, "->", obj.shape)
                except Exception:
                    pass
            f.visititems(show)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_mat.py path/to/file.mat")
    else:
        inspect(sys.argv[1])
