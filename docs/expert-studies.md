# Review a customer-owned MIMO experiment

This recipe measures the signal path of a trusted, locally supplied PyTorch model. Run it from the directory containing your project. Keep the spec, channel source, local dependencies and seeds under your own version control.

```sh
wannado-wce compose "UMa 3.5 GHz multi-user scheduling" --out ./wce_lab/site.json
wannado-wce diff-spec --spec ./wce_lab/site.json --set num_tx=6 num_rx=3 --save
wannado-wce study --spec ./wce_lab/site.json --example --seeds 7 11 23 \
  --train-steps 8 --out ./wce_lab/review
```

Replace `--example` with `--channel /path/to/channel.py`. The entry file defines `build_channel(spec, seed) -> torch.nn.Module`. Each fresh module in evaluation mode accepts a complex64 CPU tensor of shape `[batch, spec.num_tx]` and returns complex CPU samples of shape `[batch, spec.num_rx]`. Keep a fixed realization reproducible at a given seed. Define trainable parameters as standard PyTorch parameters. Frozen buffers and unequal antenna counts work. For a starting implementation, copy the installed file shown by `python -c "from wannado.wce.workspace import example_channel; print(example_channel.__file__)"`.

The study checks power at the module's own scale. It compares autograd against centered finite differences in real and imaginary input directions and for active trainable parameters. Per-seed errors include disconnected paths and non-finite samples. These sampled probes cover the exercised states. The optional Adam experiment rebuilds the same realization at every evaluation, fits a unit-norm transmit beam, and reports its change in linear mean received power. Improvements describe training on that realization. WCE runs the reference physics gate and seven calibration checks on its built-in reference models.

Open `review.html` offline to see the measurements, thresholds, and citations. Carry the whole directory to the reviewer. It contains the full measurement record, a reloadable spec, a LaTeX Table I, a BibTeX file and a manifest. For a signed run, set a shared secret in your shell or CI secret store and add `--signing-key-env WCE_REVIEW_KEY`. The recipient needs the same secret through a separate channel. A held study is also preserved. Exit codes are 0 for a passing study, 1 for a completed study on hold and 2 for an invalid request. Each run needs a fresh output path.


## Compare samples supplied by an RF bench or external simulator

The standalone command works with two SigMF pairs on a shared digital amplitude scale. Pass their stems or either member of each pair. The following example expects a half-amplitude digital copy. Set the nominal carrier and acceptance bounds from your own experiment.

```sh
wannado-wce capture-check bench/reference bench/attenuated \
  --carrier-hz 3500000000 --expected-gain-db -6.0206 --gain-tolerance-db 0.10 --max-peak-shift-hz 0
wannado-wce study --spec ./wce_lab/site.json --channel ./my_channel.py \
  --asset weights=./weights.pt --capture-pair bench/reference bench/attenuated \
  --expected-gain-db -6.0206 --gain-tolerance-db 0.10 --max-peak-shift-hz 0 \
  --seeds 7 11 23 --train-steps 8 --out ./wce_lab/baseline --signing-key-env WCE_REVIEW_KEY
```

A study binds the capture's center frequency to the saved spec. Use `capture-check` for recordings from a different band. The reader checks the declared clock rate, equal sample count, tuning, contiguous single-channel layout, and any declared SHA-512. It records mean squared complex amplitude, change in digital power, and the signed strongest FFT bin with its resolution. Integer counts require an explicit positive `wannado:iq_units_per_count` and the supported Wannado extension declaration (version 1.0.0). Supply a common amplitude convention for both recordings. Scalar power and peak-bin comparisons require neither sample-phase alignment nor EVM claims. To establish antenna power in dBm, a lab must provide its analog calibration chain separately. A clock or tuning mismatch produces a HOLD with the original asset identities.

## Hand off, authenticate and compare

Each `--asset NAME=PATH` identifies a controlled local file, such as a weight tensor or sibling Python module. Pass every companion file used by your channel. The packet records their names and SHA-256 digests. Deliver the files separately where IP restrictions require it. The runtime record includes Python, platform, numerical library versions and a fingerprint of the WCE Python files and registry.

```sh
wannado-wce study-verify received/baseline --signing-key-env WCE_REVIEW_KEY \
  --channel ./my_channel.py --asset weights=./weights.pt
wannado-wce study-compare received/baseline received/candidate --signing-key-env WCE_REVIEW_KEY
```

Repeat the study into a new directory after changing the channel implementation. Keep the spec, controls, seed order, software environment, recording reference and measurement protocol fixed. A matched comparison reports candidate minus baseline with original values and units for each metric. Its verdict means that a comparison could be made. Set scientific acceptance bounds in the experiment before collecting evidence. A changed reference, seed protocol or declared companion file blocks comparison.

For a signed handoff, always supply the shared key. Signed packets require it for verification. Omitting a key for an unsigned packet checks file integrity only. An intact packet can truthfully record a failed experiment. Inspect both `authenticated` and `study_passed` in the receipt. Earlier single-packet archives retain single-packet verification; matched comparison requires packets that record the runtime fingerprint and controlled inputs.
