"""
Default synthetic data set, shared by datagen, training, synthetic evaluation and in vivo prediction, so that a change
here reaches every step. The file name encodes the main parameters, so data sets with different settings coexist in
datagen/data/{train,validation,test}/; datagen overwrites a data set with the same name and writes all its arguments
to <name>.json next to it.
"""

N_COMP_LIST = [1, 2, 3, 4, 5]
NOISE_LEVEL = 0.01

def dataset_name(n_comp_list=N_COMP_LIST, noise_level= f"0.01-0.05", n_signal=None):
    """comp_setup_<fixed|dynamic>__max_n_comp_<>__min_n_comp_<>__noise_<>__n_signal_values_<>; n_signal None = length
    of the default (CFIN) protocol."""
    if n_signal is None:
        from invivo.datasets import cfin_protocol_file
        with open(cfin_protocol_file()) as f:
            n_signal = sum(1 for line in f if line.strip())
    lo, hi = min(n_comp_list), max(n_comp_list)
    setup = "fixed" if lo == hi else "dynamic"
    return f"comp_setup_{setup}__max_n_comp_{hi}__min_n_comp_{lo}__noise_{noise_level}__n_signal_values_{n_signal}"
