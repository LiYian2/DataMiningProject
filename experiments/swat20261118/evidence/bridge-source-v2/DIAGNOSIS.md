# Constructor binding correction before bridge v2

The instrumented native detect_fit function owns a copied globals dictionary.
The v1 context changed module.CATCHModel but left that copied CATCHModel binding
pointing at the original class. Strict attention class-method and current-cycle
changes still applied, but checked-model and stable-sampler installation were
bypassed. The root operator stopped and retained the two early v1 runs; no v1
checkpoint or detection result will be admitted as a v2 fit.

The corrected context explicitly binds its compiled constructor to BridgeModel,
then identity-checks every referenced native global (including RecordedStopping)
against the active module. Fault injection through actual detect_fit proves a
nonfinite released mask raises MaskSamplerNonfinite; the stable override is
installed exactly once, completes two normal fixture epochs, invokes the supplied
RecordedStopping and writes a checkpoint equal to its actual best state. Original
released-loop weight/optimizer/best/RNG/pending-gradient bitwise parity also passes.

Training plan/source SHA changes require a new bridge-v2 directory and nine new
job identities. The original v1 source, plan, receipts and failed/aborted outputs
remain evidence. No CATCH or earlier experiment source was edited.
