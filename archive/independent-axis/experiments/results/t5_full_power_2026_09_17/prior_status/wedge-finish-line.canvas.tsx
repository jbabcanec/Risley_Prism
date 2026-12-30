import { Button, Card, CardBody, Divider, Grid, H1, H2, Row, Stack, Table, Text, useCanvasAction, useHostTheme, useState } from "cursor/canvas";

const root = "C:/Users/josep/Dropbox/Babcanec Works/Mathematics/Wedge";
const targets = [
  { id: "T1", title: "Model and success rule", status: "Defined", foundation: true, have: "Original full18 prior, ordered three-prism model, deterministic guarantees and strict native error below 0.001.", need: "Keep compatible physical outputs distinct from impossibility for every estimator. Preserve every unknown and the original tolerance.", done: "A fixed input/output contract with no silent calibration or reduced problem.", deps: "Foundation", proof: "HANDOFF.md" },
  { id: "T2", title: "Sound physical bounds", status: "Building blocks proved", foundation: true, have: "Exact graph, affine fibers, reverse optics and regional bounds. The terminal slope now has a unique guarded quartic inverse conditional on its unknown upstream arguments.", need: "The mathematical operator still needs integrated implementation and end-to-end validation in T8–T9.", done: "Every compatible full18 system is retained by the stated representations and enclosures.", deps: "T1", proof: "paper/REGULAR_OPTICAL_BOUNDS_2026_09_17.md" },
  { id: "T3", title: "Local recovery and certification", status: "Established conditionally", foundation: true, have: "Local refinement and deterministic certificates; 15,759 archived admissible truths have local injectivity boxes.", need: "Find the correct regions from observations. Truth-centered boxes cannot initialize the blind inverse.", done: "The local step works under its certified hypotheses after global localization.", deps: "T1–T2; blind use needs T5", proof: "HANDOFF.md" },
  { id: "T4", title: "Observation/model bridge", status: "Partial", foundation: false, have: "Exact-grid mathematical contract and documented archive provenance gaps.", need: "Bind observations, timestamps, model revision, rounding and deterministic discrepancy. Regenerated arrays cannot silently replace missing originals.", done: "Every reported result has a validated data/model contract; noiseless and finite-noise claims remain separate.", deps: "Parallel to T5–T7; required for original-data claims", proof: "paper/EXACT_DECISION_ENGINE.md" },
  { id: "T5", title: "Global finite-scan localization", status: "OPEN · sprint gate not passed", foundation: false, have: "A complete affine-chart cover represents all 36 attained native extrema on the compact moderate-observation class, including rank loss. Conditional rotor reconstruction and buffered witness exchange are exact substeps.", need: "Solve the fourteen-variable nonlinear feasibility and extremum problems, including singular witnesses and strict equality. No optical global confinement was completed this sprint.", done: "All distant alternatives are globally accounted for at the requested full18 accuracy. Supporting lemmas and conditional inverses do not close this target.", deps: "T1–T2; coupled to T6–T7", proof: "paper/T5_SPRINT_VERDICT_2026_09_17.md" },
  { id: "T6", title: "Exceptions and strict boundaries", status: "Partial · cubic noise limit", foundation: false, have: "Glass/wedge compensation gives index separation 0.003 but all-time scan difference below 0.000008322. At noise allowance 0.00001, the native error floor is 0.0015 on an explicit family with distinct speeds and positive wedges.", need: "Produce complete exceptional decisions with useful resources. Exact equality-inclusive decidability was already proved; arbitrary center/counterexample iteration can still fail to terminate at equality.", done: "A complete decision mechanism covers the admitted cases. Examples alone do not classify the remainder; unresolved cases remain unfinished.", deps: "T1–T2; coupled to T5", proof: "paper/REGULAR_CUBIC_NOISE_2026_09_17.md" },
  { id: "T7", title: "Useful global computation", status: "OPEN · stronger regional tests", foundation: false, have: "Moving cofactor weights exclude a whole synthetic region where fixed output hyperplanes fail. A conditional quartic gives one exact optical substep. Earlier sufficient uniform partition bounds remain impractical.", need: "Prove useful complete optical confinement and handle strict equality. Synthetic exclusions and exact decidability do not establish optical runtime.", done: "A useful cost bound or delimited performance evidence supports the claimed scope. Generic decidability does not supply this.", deps: "T5–T6; guides which research routes survive", proof: "paper/REGULAR_COUPLED_EXCLUSION_2026_09_17.md" },
  { id: "T8", title: "One certified full18 solver", status: "Partial components", foundation: false, have: "Local solvers, exact query components and certificate primitives. The new global optical pipeline has not run.", need: "Integrate existence, search, affine reconstruction, output rounding, global native accuracy, ambiguity, incompatibility and resource handling.", done: "One frozen implementation returns complete outputs with independently checkable evidence; timeouts retain unresolved regions.", deps: "T4–T7", proof: "paper/EXACT_DECISION_ENGINE.md" },
  { id: "T9", title: "Independent frozen validation", status: "Open", foundation: false, have: "Historical runs and exact algebra controls; neither benchmarks the new global method.", need: "Freeze the algorithm and protocol, prohibit case tuning/truth-assisted search, independently replay certificates and account for every attempt.", done: "Evidence supports the precise claim and resource scope. A finite benchmark does not establish universal recovery.", deps: "T8; optical campaign stops still apply", proof: "HANDOFF.md" },
  { id: "T10", title: "Archive closure and final claims", status: "Deferred until T1–T9", foundation: false, have: "The user has deferred this target. Historical counts remain 504 saved recoveries and 15,255 admissible specifications without one.", need: "After T1–T9 are complete, produce the disjoint outcome ledger and align the final manuscript with the evidence.", done: "The requested historical resolution is supplied. Noise obstruction, invalid truth and recovered observation are kept distinct.", deps: "Start only after T1–T9 are complete", proof: "paper/FINISH_LINE.md" }
];

export default function WedgeFinishLine() {
  const theme = useHostTheme();
  const dispatch = useCanvasAction();
  const [filter, setFilter] = useState("All targets");
  const [selected, setSelected] = useState("T5");
  const visible = targets.filter(t => filter === "All targets" || (filter === "Foundations" ? t.foundation : !t.foundation));
  const detail = targets.find(t => t.id === selected) || targets[4];
  const open = (path: string) => dispatch({ type: "openFile", path: `${root}/${path}` });
  const changeFilter = (value: string) => {
    setFilter(value);
    const next = targets.filter(t => value === "All targets" || (value === "Foundations" ? t.foundation : !t.foundation));
    if (!next.some(t => t.id === selected)) setSelected(next[0].id);
  };
  return <Stack gap={22} style={{ padding: 24, maxWidth: 1200, margin: "0 auto", color: theme.text.primary, background: theme.bg.editor }}>
    <Stack gap={8}>
      <Text size="small" tone="secondary">RISLEY FULL18 · TARGET MAP · SEPTEMBER 17, 2026</Text>
      <H1>The end is a certified global decision from the scan</H1>
      <Text>Recover all 18 unknowns to strict native error below 0.001, or rigorously characterize why that accuracy is unavailable under the declared observation contract. A safe UNRESOLVED answer preserves honesty; it does not complete the all-case objective.</Text>
      <Text weight="semibold">The foundations are substantial. Three scientific gates remain: global localization, complete exceptional-case decisions, and useful global computation.</Text>
      <Text tone="secondary">No percentage or completion date is justified. A count of finished lemmas would hide the difficulty of the central breakthrough.</Text>
    </Stack>
    <Grid columns="repeat(auto-fit, minmax(260px, 1fr))" gap={24}>
      <Stack gap={5}><H2>Current target: T5</H2><Text>The latest sprint did not pass the completion gate. Affine branch coverage advanced; complete global nonlinear confinement remains open. Each sprint keeps one existing target and fixed acceptance criteria.</Text></Stack>
      <Stack gap={5}><H2>Execution: T7 → T8 → T9</H2><Text>Make the global search practical, integrate all certificates, then validate one frozen method independently.</Text></Stack>
      <Stack gap={5}><H2>T10 is deferred</H2><Text>Archive closure and final manuscript claims begin only after T1–T9 are complete. No recovery or archive classification count changed in this mathematical pass.</Text></Stack>
    </Grid>
    <Divider />
    <Row gap={8} wrap>{["All targets", "Remaining obligations", "Foundations"].map(value => <Button key={value} variant={filter === value ? "primary" : "secondary"} onClick={() => changeFilter(value)}>{value}</Button>)}</Row>
    <Grid columns="repeat(auto-fit, minmax(350px, 1fr))" gap={24} align="start">
      <Stack gap={8}>
        <H2>Targets and current status</H2>
        <Table headers={["Target", "Status"]} rows={visible.map(t => [<Button key={t.id} variant={selected === t.id ? "primary" : "ghost"} onClick={() => setSelected(t.id)}>{t.id} · {t.title}</Button>, t.status])} />
        <Text size="small" tone="secondary">Select a target to see its exact completion condition. Status means the scope described, not a weighted share of total progress.</Text>
      </Stack>
      <Card><CardBody><Stack gap={14}>
        <Text size="small" tone="secondary">{detail.id} · {detail.status}</Text>
        <H2>{detail.title}</H2>
        <Stack gap={5}><Text weight="semibold">What we have</Text><Text>{detail.have}</Text></Stack>
        <Stack gap={5}><Text weight="semibold">Remaining obligation</Text><Text>{detail.need}</Text></Stack>
        <Stack gap={5}><Text weight="semibold">This target closes when</Text><Text>{detail.done}</Text></Stack>
        <Text size="small" tone="secondary">Dependencies: {detail.deps}</Text>
        <Button variant="secondary" onClick={() => open(detail.proof)}>Open supporting record</Button>
      </Stack></CardBody></Card>
    </Grid>
    <Divider />
    <Grid columns="repeat(auto-fit, minmax(320px, 1fr))" gap={26}>
      <Stack gap={8}><H2>Alternative routes, not extra finish lines</H2><Text>Signed observation inequalities, reverse optics, ray-coordinate charts, branch-locus theory, spectral methods and exact elimination compete to solve T5–T7. We do not need all of them to succeed.</Text><Text tone="secondary">Full new Lean formalizations, arbitrary prism counts, new sensors and a richer optical model are optional extensions unless separately requested.</Text></Stack>
      <Stack gap={8}><H2>How progress will be reported</H2><Text>Which target changed; the evidence that changed it; what remains; and whether the resolved archive ledger changed. Tests of algebra and new representations are supporting evidence, not new recoveries.</Text><Text tone="secondary">The stopped optical campaigns remain stopped. This roadmap is not authorization to restart them. Original-data claims need T4 even while ideal-model mathematics proceeds.</Text></Stack>
    </Grid>
    <Row gap={10} wrap><Button variant="secondary" onClick={() => open("paper/FINISH_LINE.md")}>Full acceptance criteria</Button><Button variant="secondary" onClick={() => open("paper/ATTACK_CONTINUATION_2026_09_17.md")}>Latest mathematical results</Button><Button variant="ghost" onClick={() => open("DIARY.md")}>Authoritative research log</Button></Row>
    <Text size="small" tone="secondary">Source: HANDOFF.md, DIARY.md and ATTACK_CONTINUATION_2026_09_17.md · Updated September 17, 2026 after the continued mathematical attack. Exact scalar controls and independent proof reviews; no optical evaluations or new archive classifications.</Text>
  </Stack>;
}
