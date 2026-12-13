import numpy as np

from . import nightly as n
from .cascade import teacher_features

BASE=list(n.FEATURES)
EXTRA=['sasrec_score','sasrec_rank','sasrec_gap','sasrec_als_agree','sasrec_audio_agree']

class NeuralStage(n.Stage):
    neural=None
    def features(self,rows,chosen=None):
        names=n.FEATURES
        try:
            n.FEATURES=BASE
            x=super().features(rows,chosen)
        finally:
            n.FEATURES=names
        if self.neural is None: return x
        result=[]
        for i,row in enumerate(rows):
            p=np.arange(self.cfg['k']) if chosen is None else chosen[i]
            s=np.asarray(self.neural[row]); order=np.lexsort((self.candidates[row],-s))
            ranks=np.empty(len(s),dtype=np.int32); ranks[order]=np.arange(1,len(s)+1)
            result.append(np.column_stack([s[p],ranks[p],s.max()-s[p],
                (ranks[p]<=10)&(self.ranks[row,p,0]<=100),
                (ranks[p]<=10)&(self.ranks[row,p,1]<=100)]).astype(np.float32))
        return np.column_stack([x,np.concatenate(result)])

class CascadeStage(NeuralStage):
    teacher = None
    per_source = 100

    def features(self, rows, chosen=None):
        x = super().features(rows, chosen)
        if self.teacher is None: return x
        extra = []
        for i, row in enumerate(rows):
            pos = np.arange(self.cfg['k']) if chosen is None else chosen[i]
            extra.append(teacher_features(self.candidates[row], self.teacher[row],
                                          self.neural[row], pos, self.per_source))
        return np.column_stack([x, np.concatenate(extra)])
