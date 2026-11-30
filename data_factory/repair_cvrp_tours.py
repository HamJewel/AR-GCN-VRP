"""Repair capacity violations in the project's batched CVRP .npy labels."""

import argparse
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


BATCH_SIZE = 256


def repair_batch(tours, demands, offset):
    customers = tours[:, 1:, 0]
    returns = tours[:, 1:, 1]
    expected = np.arange(1, tours.shape[1])
    invalid = ((tours[:, 0] != 0).any(axis=1)
               | (np.sort(customers, axis=1) != expected).any(axis=1)
               | ((returns != 0) & (returns != 1)).any(axis=1))
    if invalid.any():
        raise ValueError(f'Tour {offset + np.flatnonzero(invalid)[0]} has invalid nodes or return flags')

    capacity = demands[:, 0].astype(np.float64)
    customer_demands = np.take_along_axis(demands, customers, axis=1).astype(np.float64)
    invalid = (~np.isfinite(capacity) | (capacity <= 0)
               | (~np.isfinite(customer_demands) | (customer_demands < 0)
                  | (customer_demands > capacity[:, None])).any(axis=1))
    if invalid.any():
        raise ValueError(f'Instance {offset + np.flatnonzero(invalid)[0]} has invalid capacity or demands')

    repaired = tours.copy()
    repaired[:, -1, 1] = 1
    load = np.zeros(len(tours), dtype=np.float64)
    # Allow for floating point summation when the demands are fractional.
    tolerance = capacity * 1e-12 if demands.dtype.kind == 'f' else 0
    for j, demand in enumerate(customer_demands.T, start=1):
        overflow = load + demand > capacity + tolerance
        repaired[overflow, j - 1, 1] = 1
        load = np.where(overflow, demand, load + demand)
        load[repaired[:, j, 1] == 1] = 0
    changed = (repaired[:, :, 1] != tours[:, :, 1]).any(axis=1)
    return repaired, changed


def route_lengths(tours, geometry, instance_ids, coordinates):
    starts = np.where(tours[:, :-1, 1] == 1, 0, tours[:, :-1, 0])
    customers = tours[:, 1:, 0]
    route_ids, end_positions = np.nonzero(tours[:, 1:, 1])
    endpoints = customers[route_ids, end_positions]
    if coordinates:
        origins = geometry[instance_ids[:, None], starts].astype(np.float64)
        destinations = geometry[instance_ids[:, None], customers].astype(np.float64)
        legs = np.linalg.norm(destinations - origins, axis=-1)
        depot = geometry[instance_ids[route_ids], 0].astype(np.float64)
        returns = np.linalg.norm(destinations[route_ids, end_positions] - depot, axis=-1)
    else:
        legs = geometry[instance_ids[:, None], starts, customers]
        returns = geometry[instance_ids[route_ids], endpoints, 0]
    lengths = legs.sum(axis=1, dtype=np.float64)
    np.add.at(lengths, route_ids, returns)
    return lengths


def stage_repairs(tours_file, staged_file, lengths, demands, geometry, coordinates):
    tours = np.load(tours_file, mmap_mode='r')
    staged = None
    try:
        if (tours.ndim != 3 or tours.shape[0] == 0 or tours.shape[1] < 2
                or tours.shape[2] != 2 or tours.dtype.kind not in 'iu'):
            raise ValueError('Tours must be a nonempty integer array of shape (B, N + 1, 2)')
        count, nodes, _ = tours.shape
        if (lengths.shape != (count,) or lengths.dtype.kind != 'f'
                or not np.isfinite(lengths).all() or (lengths < 0).any()):
            raise ValueError('Lengths must contain one finite nonnegative float per tour')
        if (demands.ndim != 2 or demands.shape[0] < count or demands.shape[1] != nodes
                or demands.dtype.kind not in 'iuf'):
            raise ValueError('Demands must contain capacity and customer demands for each tour')
        expected_shape = (nodes, 2) if coordinates else (nodes, nodes)
        if (geometry.shape[1:] != expected_shape or geometry.shape[0] < count
                or geometry.dtype.kind not in 'iuf'):
            raise ValueError('Geometry must contain matching coordinates or edge matrices for each tour')

        before = lengths.mean(dtype=np.float64)
        invalid_count = 0
        for start in range(0, count, BATCH_SIZE):
            stop = min(start + BATCH_SIZE, count)
            repaired, changed = repair_batch(tours[start:stop], demands[start:stop], start)
            if changed.any():
                ids = np.flatnonzero(changed) + start
                lengths[ids] = route_lengths(repaired[changed], geometry, ids, coordinates)
                if not np.isfinite(lengths[ids]).all() or (lengths[ids] < 0).any():
                    raise ValueError(f'Invalid recomputed lengths in instances {start} through {stop - 1}')
                if staged is None:
                    staged = np.lib.format.open_memmap(staged_file, mode='w+', dtype=tours.dtype, shape=tours.shape)
                    staged[:] = tours
                staged[ids] = repaired[changed]
                invalid_count += len(ids)
        if staged is not None:
            staged.flush()
        return invalid_count, before
    finally:
        del staged, tours


def repair_files(tours_file, lengths_file, demands_file, *, nodes_file=None, edges_file=None):
    if (nodes_file is None) == (edges_file is None):
        raise ValueError('Provide exactly one of nodes_file or edges_file')
    tours_file, lengths_file = Path(tours_file).resolve(), Path(lengths_file).resolve()
    geometry_file = nodes_file if nodes_file is not None else edges_file
    paths = {tours_file, lengths_file, Path(demands_file).resolve(), Path(geometry_file).resolve()}
    if len(paths) != 4:
        raise ValueError('Tours, lengths, demands, and geometry must be separate files')

    lengths = np.load(lengths_file)
    demands = np.load(demands_file, mmap_mode='r')
    geometry = np.load(geometry_file, mmap_mode='r')
    with TemporaryDirectory(dir=tours_file.parent) as tours_tmp:
        staged_tours = Path(tours_tmp) / 'tours.npy'
        invalid_count, before = stage_repairs(
            tours_file, staged_tours, lengths, demands, geometry, nodes_file is not None
        )
        if invalid_count:
            with TemporaryDirectory(dir=lengths_file.parent) as lengths_tmp:
                staged_lengths = Path(lengths_tmp) / 'lengths.npy'
                backup_lengths = Path(lengths_tmp) / 'original.npy'
                np.save(staged_lengths, lengths)
                shutil.copyfile(lengths_file, backup_lengths)
                os.replace(staged_lengths, lengths_file)
                try:
                    os.replace(staged_tours, tours_file)
                except OSError:
                    os.replace(backup_lengths, lengths_file)
                    raise
    after = lengths.mean(dtype=np.float64)
    change = after - before
    ratio = f'{change / before:+.4%}' if before else 'n/a (zero original mean)'
    print(f'Invalid CVRP tours: {invalid_count}/{len(lengths)} ({invalid_count / len(lengths):.4%})')
    print(f'Average length before repair: {before:.8f}')
    print(f'Average length after repair:  {after:.8f}')
    print(f'Average length change:        {change:+.8f} ({ratio})')


def main():
    parser = argparse.ArgumentParser(description='Repair CVRP tours and update their saved lengths in place.')
    parser.add_argument('--tours', required=True, help='Path to the CVRP tours .npy file')
    parser.add_argument('--lengths', required=True, help='Path to the lengths .npy file')
    parser.add_argument('--demands', required=True, help='Path to demands.npy (capacity in column 0)')
    geometry = parser.add_mutually_exclusive_group(required=True)
    geometry.add_argument('--nodes', help='Path to Euclidean coordinates .npy (SCVRP)')
    geometry.add_argument('--edges', help='Path to directed distance matrices .npy (ACVRP)')
    args = parser.parse_args()
    try:
        repair_files(args.tours, args.lengths, args.demands, nodes_file=args.nodes, edges_file=args.edges)
    except (OSError, ValueError) as error:
        parser.exit(1, f'CVRP repair failed: {error}\n')


if __name__ == '__main__':
    main()
