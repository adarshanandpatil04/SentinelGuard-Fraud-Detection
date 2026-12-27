"""Two-layer GraphSAGE for fraud rings (needs torch and torch_geometric). Usage: python -m sentinel.gnn"""
if __name__ == "__main__":
    import torch, torch.nn.functional as F
    from torch_geometric.nn import SAGEConv
    torch.manual_seed(0)
    n = 1000; y = torch.zeros(n, dtype=torch.long); y[:50] = 1          # synthetic: 50 ring accounts
    x = torch.randn(n, 8) + .5 * y[:, None]
    edges = torch.cat([torch.randint(0, n, (2, 2000)), torch.randint(0, 50, (2, 300))], 1)
    edges = torch.cat([edges, edges.flip(0)], 1)
    order = torch.randperm(n); train, test = order[:700], order[700:]
    a, b = SAGEConv(8, 16), SAGEConv(16, 2)
    net = lambda: b(F.relu(a(x, edges)), edges)
    opt = torch.optim.Adam(list(a.parameters()) + list(b.parameters()), lr=.01)
    for _ in range(100):
        opt.zero_grad()
        F.cross_entropy(net()[train], y[train], weight=torch.tensor([1., 19.])).backward()
        opt.step()
    pred = net().argmax(1)[test]; truth = y[test]
    print("test recall", ((pred == 1) & (truth == 1)).sum().item() / max(truth.sum().item(), 1))
    print("test false positive rate", ((pred == 1) & (truth == 0)).sum().item() / (truth == 0).sum().item())
