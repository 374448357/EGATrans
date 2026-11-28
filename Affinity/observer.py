"""A stopping observer never controls or terminates the training loop."""
from dataclasses import dataclass,asdict
import math


@dataclass
class ShadowStop:
    mode:str
    patience:int=30
    min_delta:float=0.
    best:float=None
    best_epoch:int=0
    trigger_epoch:int=None

    def update(self,epoch,value):
        if self.trigger_epoch is not None:
            return dict(improved=False,triggered=False)
        finite=value is not None and math.isfinite(value)
        improved=finite and (self.best is None or
            (value>self.best+self.min_delta if self.mode=='max' else value<self.best-self.min_delta))
        if improved:
            self.best=float(value)
            self.best_epoch=epoch
        triggered=self.best is not None and epoch-self.best_epoch>=self.patience
        if triggered:
            self.trigger_epoch=epoch
        return dict(improved=improved,triggered=triggered)

    def state(self):
        return asdict(self)
