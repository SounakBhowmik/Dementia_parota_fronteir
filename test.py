from DualHead import *

#====================================================#
#********************** Testing *********************#
#====================================================#
def test_backbone():
    print("Testing backbone...")
    model = SmallResNetBackbone()
    model.train()

    x = torch.randn(4, 1, 128, 128)  # batch of grayscale images
    out = model(x)

    assert out.shape == (4, 128), f"Expected (4,128), got {out.shape}"
    assert torch.isfinite(out).all(), "NaNs in backbone output"

    loss = out.mean()
    loss.backward()

    print("✓ Backbone test passed")
test_backbone()

def test_classical_head():
    print("Testing classical head...")
    head = ClassicalHead()
    head.train()

    features = torch.randn(4, 128)
    logits = head(features)

    assert logits.shape == (4, 1), f"Expected (4,1), got {logits.shape}"

    targets = torch.randint(0, 2, (4, 1)).float()
    criterion = torch.nn.BCEWithLogitsLoss()

    loss = criterion(logits, targets)
    loss.backward()

    print("✓ Classical head test passed")
test_classical_head()

def test_quantum_head():
    print("Testing quantum head...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    head = QuantumHead().to(device)
    head.train()

    features = torch.randn(2, 128).to(device)
    logits = head(features)

    assert logits.shape == (2, 1), f"Expected (2,1), got {logits.shape}"
    assert torch.isfinite(logits).all(), "NaNs in quantum output"

    targets = torch.randint(0, 2, (2, 1)).float().to(device)
    criterion = torch.nn.BCEWithLogitsLoss()

    loss = criterion(logits, targets)
    loss.backward()

    print("✓ Quantum head test passed")

test_quantum_head()

def test_dual_head_model():
    print("Testing dual-head model...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DualHeadModel().to(device)
    model.train()

    x = torch.randn(2, 1, 128, 128).to(device)
    logits_c, logits_q = model(x)

    assert logits_c.shape == (2, 1)
    assert logits_q.shape == (2, 1)

    targets = torch.randint(0, 2, (2, 1)).float().to(device)
    criterion = torch.nn.BCEWithLogitsLoss()

    loss = criterion(logits_c, targets) + criterion(logits_q, targets)
    loss.backward()

    print("✓ Dual-head model test passed")

test_dual_head_model()
