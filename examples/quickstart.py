"""Minimal OpenArm Dataset API example.

Usage:
    python examples/quickstart.py /path/to/openarm/dataset
"""

from __future__ import annotations

import argparse

import openarm_dataset


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset_root", help="Directory containing metadata.yaml and episodes/")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--hz", type=float, default=30.0)
    args = parser.parse_args()

    ds = openarm_dataset.Dataset(args.dataset_root)

    print("version:", ds.meta.version)
    print("episodes:", ds.num_episodes)
    print("tasks:", ds.meta.tasks)
    print("cameras:", ds.camera_names)

    obs = ds.load_obs(args.episode)
    action = ds.load_action(args.episode, use_unixtime=True)
    cameras = ds.load_cameras(args.episode)

    print("obs keys:", sorted(obs))
    print("action keys:", sorted(action))

    first_obs_key = sorted(obs)[0]
    print("first obs shape:", first_obs_key, obs[first_obs_key].shape)

    if "head" in cameras:
        head = cameras["head"]
        print("head frames:", head.num_frames)
        print("head timestamps:", head.load_timestamps()[:3])
        print("first head frame shape:", head.get_frame(0).load().shape)

    samples = ds.sample(hz=args.hz, episode_index=args.episode)
    print("samples:", len(samples))
    if samples:
        sample = samples[0]
        print("sample timestamp:", sample.timestamp)
        print("sample obs keys:", sorted(sample.obs))
        print("sample action keys:", sorted(sample.action))
        print("sample camera keys:", sorted(sample.cameras))


if __name__ == "__main__":
    main()
