"""Stand-ins for the database in unit tests: a cursor that behaves like the raw_posts insert, and a connection around it."""


class FakeCursor:
    """Emulates `INSERT ... ON CONFLICT (source, external_id) DO NOTHING`: rowcount is 1 for a new post, 0 for a repeat."""

    def __init__(self, existing=()):
        self.seen = set(existing)
        self.rows = []
        self.rowcount = 0

    def execute(self, sql, params=None):
        key = (params["source"], params["external_id"])
        self.rows.append(params)
        self.rowcount = 0 if key in self.seen else 1
        self.seen.add(key)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeConnection:
    def __init__(self, cursor=None):
        self.cur = cursor or FakeCursor()

    def cursor(self):
        return self.cur

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
