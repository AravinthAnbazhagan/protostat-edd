# coding=utf-8
"""
PrototypicalBatchSampler
========================
Copied exactly from the Type-LDD base paper.
No changes — this component is fully generic and works identically
for ProtoStat-EDD because it only depends on class labels,
not on the input features.
"""

import numpy as np
import torch


class PrototypicalBatchSampler(object):
    '''
    PrototypicalBatchSampler: yield a batch of indexes at each iteration.
    Indexes are calculated by keeping in account 'classes_per_it' and
    'num_samples'. At every iteration the batch indexes will refer to
    'num_support' + 'num_query' samples for 'classes_per_it' random classes.

    __len__ returns the number of episodes per epoch (= self.iterations).
    '''

    def __init__(self, labels, classes_per_it, num_samples, iterations):
        '''
        Args:
        - labels         : array of class labels for every sample in the dataset
        - classes_per_it : number of random classes per episode (Nc)
        - num_samples    : Ns + Nq — total samples per class per episode
        - iterations     : episodes per epoch
        '''
        super(PrototypicalBatchSampler, self).__init__()
        self.labels         = labels
        self.classes_per_it = classes_per_it
        self.sample_per_class = num_samples
        self.iterations     = iterations

        self.classes, self.counts = np.unique(self.labels, return_counts=True)
        self.classes = torch.LongTensor(self.classes)

        # Matrix of shape (n_classes, max_samples_per_class)
        # Each row holds the dataset indices for that class
        self.idxs   = range(len(self.labels))
        self.indexes = np.empty(
            (len(self.classes), max(self.counts)), dtype=int
        ) * np.nan
        self.indexes = torch.Tensor(self.indexes)
        self.numel_per_class = torch.zeros_like(self.classes)

        for idx, label in enumerate(self.labels):
            label_idx = np.argwhere(self.classes == label).item()
            self.indexes[
                label_idx,
                np.where(np.isnan(self.indexes[label_idx]))[0][0]
            ] = idx
            self.numel_per_class[label_idx] += 1

    def __iter__(self):
        '''Yield one batch (episode) of dataset indices per iteration.'''
        spc = self.sample_per_class
        cpi = self.classes_per_it

        for it in range(self.iterations):
            batch   = torch.LongTensor(spc * cpi)
            c_idxs  = torch.randperm(len(self.classes))[:cpi]

            for i, c in enumerate(self.classes[c_idxs]):
                s = slice(i * spc, (i + 1) * spc)
                label_idx   = torch.arange(len(self.classes)).long()[
                    self.classes == c
                ].item()
                sample_idxs = torch.randperm(
                    self.numel_per_class[label_idx]
                )[:spc]
                batch[s] = self.indexes[label_idx][sample_idxs]

            batch = batch[torch.randperm(len(batch))]
            yield batch

    def __len__(self):
        return self.iterations
