"""Verify both development panels before sealing the revised qualification manifest."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from actor_qualification.run import digest
from actor_requalification.analyze import verified_panel
from actor_requalification.run import validate_lock
from live_repository.benchmark import save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    args = parser.parse_args()
    out = args.evidence/'qualification-freeze.json'
    if out.exists():
        raise FileExistsError(out)
    if any(args.evidence.glob('qualification-revised.*')):
        raise ValueError('Qualification output already exists')
    lock = validate_lock()
    checks = {}
    for variant in ('original', 'revised'):
        key = 'development-'+variant
        summary, _ = verified_panel(args.evidence,key)
        if summary['lock'] != lock:
            raise ValueError(f'Different development lock: {key}')
        checks[variant] = digest(args.evidence/(key+'.json'))
    save(out, {'qualification_variant':'revised', 'lock_sha256':lock,
               'development_summary_sha256':checks, 'frozen_utc':datetime.now(timezone.utc).isoformat()})


if __name__=='__main__':
    main()
