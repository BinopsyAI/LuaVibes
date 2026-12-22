from .prototype import Parser, Prototype


class Lua54(Parser):
    def integer(self) -> int:
        return self.r.varint(stop_bit=True)

    def string(self) -> bytes | None:
        n = self.r.varint(stop_bit=True, bits=64)
        return self.string_bytes(n - 1, terminated=False) if n else None

    def anchors(self, n: int) -> list[tuple[int, int]]:
        return [(self.integer(), self.integer()) for _ in range(n)]

    def lines(self, proto: Prototype) -> list[int]:
        deltas = self.r.take(self.count("line", limit=len(proto.code)))
        anchors = self.anchors(self.count("line anchor", 2, len(deltas)))
        result: list[int] = []
        line = proto.line_defined
        index = 0
        for pc, delta in enumerate(deltas):
            if delta == 128:
                if index >= len(anchors) or anchors[index][0] != pc:
                    self.r.fail(f"missing absolute line for instruction {pc}")
                line = anchors[index][1]
                index += 1
            else:
                line += delta if delta < 128 else delta - 256
            result.append(line)
        if index != len(anchors):
            self.r.fail("unused absolute line information")
        return result
