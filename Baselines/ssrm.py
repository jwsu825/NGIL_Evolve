import random

import dgl
import torch

from .mmd import MMD


class SSRM:
    """
    Structural-Shift-Risk-Mitigation regularizer (Algorithm 1 of the paper).

    With I a set of vertices sampled from the previous tasks and g the current GNN encoder, it adds

        alpha * MMD^2(Z_bef, Z_new) + beta * MMD^2(Z_bef, Z_aft)

    to the training loss of the host method, where
        Z_bef = g(I) on the graph of the previous task,
        Z_aft = g(I) on the graph of the current task,
        Z_new = g(V_i), the vertices of the new task on the current graph.

    As in Algorithm 1, all three use the current parameters and are differentiated through. g is the
    input of the last layer (`second_last_h`), the last layer being the task classifier f.
    Eq. 3 of the paper swaps the names alpha and beta with respect to Algorithm 1.
    """

    def __init__(self, args):
        self.enabled = bool(args.SSRM)
        self.alpha = args.ssrm_alpha
        self.beta = args.ssrm_beta
        self.n_samples = args.ssrm_samples
        self.nb_sampler = args.nb_sampler
        self.device = 'cuda:{}'.format(args.gpu)

        self.task = None
        self.graph, self.local_id = None, None            # graph of the current task
        self.prev_graph, self.prev_local_id = None, None  # graph of the previous task
        self.new_ids = []  # training vertices of the current task, as ids of the full graph
        self.old_ids = []  # training vertices of all previous tasks, as ids of the full graph

    def begin_task(self, t, g, train_ids):
        """Call at the start of every observe; it only acts when the task changes."""
        if not self.enabled or t == self.task:
            return
        if self.task is not None:
            self.prev_graph, self.prev_local_id = self.graph, self.local_id
            self.old_ids.extend(self.new_ids)
        self.task = t
        self.graph = g.cpu()
        full_ids = self.graph.ndata[dgl.NID]
        self.local_id = {full: local for local, full in enumerate(full_ids.tolist())}
        self.new_ids = full_ids[torch.as_tensor(train_ids, dtype=torch.long)].tolist()

    def batch_embedding(self, net, blocks):
        """
        Embeddings of the output vertices of the last net.forward_batch(blocks, ...). second_last_h
        also holds their sampled neighbours; in a DGL block the output vertices come first.
        """
        return net.second_last_h[:blocks[-1].number_of_dst_nodes()]

    def _embed(self, net, graph, local_id, full_ids):
        seeds = [local_id[i] for i in full_ids]
        dataloader = dgl.dataloading.NodeDataLoader(graph, seeds, self.nb_sampler, batch_size=len(seeds),
                                                    shuffle=False, drop_last=False)
        for _, _, blocks in dataloader:  # a single batch
            blocks = [b.to(device=self.device) for b in blocks]
            net.forward_batch(blocks, blocks[0].srcdata['feat'])
            return self.batch_embedding(net, blocks)

    def penalty(self, net, z_new):
        """
        :param z_new: embeddings of new-task vertices. Read them before calling this method, because
                      the forward passes below overwrite net.second_last_h.
        """
        if not self.enabled or self.prev_graph is None:
            return 0.
        old_ids = random.sample(self.old_ids, min(self.n_samples, len(self.old_ids)))
        z_bef = self._embed(net, self.prev_graph, self.prev_local_id, old_ids)
        z_aft = self._embed(net, self.graph, self.local_id, old_ids)
        if z_new.shape[0] > self.n_samples:
            z_new = z_new[torch.randperm(z_new.shape[0], device=z_new.device)[:self.n_samples]]
        return self.alpha * MMD(z_bef, z_new) + self.beta * MMD(z_bef, z_aft)
