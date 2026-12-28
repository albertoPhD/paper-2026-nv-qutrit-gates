"""Check Fig. 1 against closed-form times. Python 3.11+, no dependencies."""
import csv
from io import TextIOWrapper
from math import acos, hypot, pi, sqrt
from pathlib import Path
from zipfile import ZipFile


def durations(r):
    if r < 2:
        raise ValueError('Complete transfer requires a ratio of at least 2')
    w = hypot(1, r/2)
    first = acos(-4/r**2)/w
    period = 2*pi/w
    return first, period-first, period


def verify():
    errors = []
    root = 'data_set_qutrit/data_set_qutrit_fig_1/'
    with ZipFile(Path(__file__).with_name('figure-data.zip')) as z:
        with z.open(root+'nv_erc.csv') as f:
            for row in csv.DictReader(TextIOWrapper(f)):
                times = durations(float(row['Omega_over_muB']))
                names = ['muB_Tprime','muB_Tdoubleprime','muB_duration_pair']
                errors.append(max(abs(x-float(row[k])) for x,k in zip(times,names)))
        with z.open(root+'conventional_full.csv') as f:
            for row in csv.DictReader(TextIOWrapper(f)):
                errors.append(abs(pi*sqrt(2)/float(row['Omega_over_muB'])-float(row['muB_t'])))
    print(f'{len(errors)} rows checked. Max absolute timing error: {max(errors):.3g}')
    if max(errors) > 1e-9:
        raise ValueError('Timing check failed')


if __name__ == '__main__':
    verify()
