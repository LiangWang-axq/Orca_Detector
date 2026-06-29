# -*- coding: utf-8 -*-

"""Console script for orca_detector."""
import click
import os
import sys

import orca_params
from database_parser import read_files_and_extract_features
from training import train
from inference import infer, predict_file

os.environ['LC_ALL'] = 'C.UTF-8'
os.environ['LANG'] = 'C.UTF-8'

@click.group()
def main(args=None):
    click.echo(orca_params.APP_DISPLAY_NAME)
    pass


def register_commands():
    """Register CLI commands once for script and imported usage."""
    if 'features' in main.commands:
        return
    main.add_command(read_files_and_extract_features, name="features")
    main.add_command(train)
    main.add_command(infer)
    main.add_command(predict_file, name="predict-file")

    # Lazy imports for optional features (require m3u8)
    try:
        from noise_collector import collect_noise
        main.add_command(collect_noise)
    except ImportError:
        pass
    
    try:
        from live_feed_listener import live_feed_inference
        main.add_command(live_feed_inference, name="infer-live")
    except ImportError:
        pass


register_commands()


if __name__ == "__main__":
    sys.exit(main())  # pragma: no cover
