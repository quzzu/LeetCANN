"""Shape checks shared by the CLI and case generator. No device imports."""


def validate_shape(op, shape):
    batch, rows, k, cols = shape
    if op["layout"] == "Cube":
        if not (1 <= batch <= 32 and 0 < rows <= 2048 and rows % 32 == 0 and
                0 < k <= 256 and k % 32 == 0 and 0 < cols <= 2048 and cols % 64 == 0):
            raise ValueError("Cube requires B=1..32, M%32=0, N%64=0, K%32=0, M/N<=2048, K<=256")
        if op["id"] == 11 and batch != 1:
            raise ValueError("MatMul V3 uses batch=1")
    elif not (batch == 1 and k == 0 and 1 <= rows <= 65536 and 1 <= cols <= 1024):
        raise ValueError("Vector expects 1..65536 rows, 1..1024 columns")
