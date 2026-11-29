# Data02 audit

The source table has 278 rows and 40 columns. Each of the 139 experiments paired a natural-call playback with a control. Distance varied within 90 pairs and group size within 2 pairs. Distances span 5–200 m (median 80 m). Group sizes span 1–40 (median 8). All 29 track identifiers appear, with 0 labels shared across types. A single control track limits generalization across controls.

Supplementary 1 shows group sizes across 139 experiments. Counting each experiment once in each arm gives medians of 8 penguins for natural calls and 8 for controls. Fitting uses each playback's observed group size. Representative predictions use the pooled median of 8. [Group size distribution](../../题目与要求/date/Supplementary1_Distribution_of_African_penguin_group_sizes.pdf)

The overall response flag and the union of target behaviors disagree in 0 rows. See combo_counts.csv for the eight combination counts and audit_discrepancies.csv for raw conflicts, which may involve multiple fields per row. There are 9 immediate heads-up events. There are 5 approach latencies recorded with a zero event flag. The main latency analysis right-censors them at 60 seconds. There are 4 analogous vocalizations. Alternative encodings are in sensitivity.csv.

VocalRelNCalls equals max(post-playback count minus pre-playback count, 0) in 278/278 rows. VocalYesNo equals the indicator for VocalRelNCalls > 0 in 278 rows. Positive raw counts and response flags can therefore differ. Intensity uses the recorded post-playback count, adjusting for the pre-playback count. VR1–VR19 label consecutive calls within a playback. See field_audit.csv for separate counts of NA, empty strings, and literal zeros.

See design_audit.csv for counts and distance coverage and track_audit.csv for track reuse. The original methods and Table 1 specify a 60-second window. [Experimental protocol](https://ore.eu/article/view/1538/version/2510)
