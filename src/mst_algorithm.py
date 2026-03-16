class UnionFind:

    def __init__(self, n):

        self.parent = list(range(n))
        self.rank = [0]*n

    def find(self, x):

        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])

        return self.parent[x]

    def union(self, x, y):

        rootX = self.find(x)
        rootY = self.find(y)

        if rootX == rootY:
            return False

        if self.rank[rootX] < self.rank[rootY]:
            self.parent[rootX] = rootY

        elif self.rank[rootX] > self.rank[rootY]:
            self.parent[rootY] = rootX

        else:
            self.parent[rootY] = rootX
            self.rank[rootX] += 1

        return True


def kruskal(nodes, edges):

    edges.sort(key=lambda x: x[2])

    uf = UnionFind(len(nodes))

    mst = []

    for u, v, w in edges:

        if uf.union(u, v):
            mst.append((u, v, w))

    return mst
