"""Apply the two compatibility changes required by the reference Habitat-Lab setup."""
import argparse
from pathlib import Path


def patch(root):
    root = Path(root)
    sensor = root / 'habitat/tasks/vln/vln.py'
    text = sensor.read_text()
    if 'spaces.Discrete(0)' in text:
        if text.count('spaces.Discrete(0)') != 1:
            raise ValueError('Unexpected InstructionSensor source; check the Habitat revision')
        sensor.write_text(text.replace('spaces.Discrete(0)', 'spaces.Discrete(1)'))
    elif 'spaces.Discrete(1)' not in text:
        raise ValueError('InstructionSensor compatibility change could not be verified')
    requirements = root / 'habitat_baselines/rl/requirements.txt'
    lines = requirements.read_text().splitlines()
    requirements.write_text('\n'.join(line for line in lines if line.strip() != 'tensorflow==1.13.1') + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('habitat_lab')
    patch(parser.parse_args().habitat_lab)
