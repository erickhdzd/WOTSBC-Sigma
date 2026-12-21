"""Epoch-boundary recovery for trusted, locally generated training state."""
import os
from pathlib import Path

import torch

_counter = 0


class Checkpoint:
    def __init__(self, name, model, optimizer, scheduler=None):
        global _counter
        _counter += 1
        directory = os.environ.get('WOTSBC_CHECKPOINT_DIR')
        self.path = Path(directory) / f'{_counter:03d}_{name}.pt' if directory else None
        self.model, self.optimizer, self.scheduler = model, optimizer, scheduler
        self.state = {}
        if self.path is not None and self.path.exists():
            self.state = torch.load(self.path, map_location='cpu', weights_only=True)
            model.load_state_dict(self.state['model'])
            optimizer.load_state_dict(self.state['optimizer'])
            if scheduler is not None:
                scheduler.load_state_dict(self.state['scheduler'])
            torch.set_rng_state(self.state['rng'])
            if torch.cuda.is_available():
                torch.cuda.set_rng_state_all(self.state['cuda_rng'])
            print(f'Resumed {self.path.name}: epoch {self.state["epoch"]}', file=__import__('sys').stderr, flush=True)

    def save(self, epoch, **extra):
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        state = dict(epoch=epoch, model=self.model.state_dict(), optimizer=self.optimizer.state_dict(),
                     scheduler=self.scheduler.state_dict() if self.scheduler is not None else None,
                     rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [], **extra)
        temp = self.path.with_suffix('.tmp')
        torch.save(state, temp)
        temp.replace(self.path)
        print(f'{self.path.name}: epoch {epoch}', file=__import__('sys').stderr, flush=True)
