# momwire#2296: golden feed-impedance moves

Feed Z as printed (5 figures) on origin/main and on fix/2296-bs2-close-parallel,
the source row that moved most when a deck has several frequencies or
sources. `|dZ|/|Z|` is from the printed digits, so 0.0e+00 means the move
is below the fifth figure (other cells of the printout moved: currents,
pattern, or a later frequency). Limit: the rule OFF at n_qp_pair = 32 / 64,
ladder off, through the same renderer (probe9.py), where measured.

| golden | origin/main | branch | \|dZ\|/\|Z\| | rule-off limit |
|---|---|---|---|---|
| golden_printouts/bs2/eznec__decks__0014_network-connection-test.out | 120.15+33.556j | 120.17+33.599j | 3.8e-04 |  |
| golden_printouts/bs2/eznec__decks__0017_network-connection-test.out | 198.3-51.234j | 198.29-51.222j | 7.6e-05 |  |
| golden_printouts/bs2/eznec__decks__0028_17-10m-log-per-arrl-ant-book.out | 119.3-56.939j | 119.29-56.917j | 1.8e-04 |  |
| golden_printouts/bs2/eznec__decks__0036_dipole-in-free-space.out | 85.071+45.716j | 85.074+45.767j | 5.3e-04 | q32: 85.074+45.767j, q64: 85.074+45.767j |
| golden_printouts/bs2/eznec__decks__0037_dipole-in-free-space.out | 85.067+45.705j | 85.071+45.756j | 5.3e-04 |  |
| golden_printouts/bs2/eznec__decks__0063_15m-quad-ant-book-p-12-2.out | 118.69+5.1581j | 118.63+5.1944j | 5.9e-04 | q32: 118.62+5.1896j, q64: 118.63+5.1946j |
| golden_printouts/bs2/eznec__decks__0064_15m-quad-ant-book-p-12-2.out | 118.69+5.1581j | 118.63+5.1944j | 5.9e-04 |  |
| golden_printouts/bs2/eznec__decks__0067_nbs-yagi-ant-book-p-18-7.out | 12.084+3.9056j | 12.084+3.9289j | 1.8e-03 |  |
| golden_printouts/bs2/eznec__decks__0068_nbs-yagi-ant-book-p-18-7.out | 12.084+3.9056j | 12.084+3.9289j | 1.8e-03 |  |
| golden_printouts/bs2/eznec__decks__0069_w8jk-with-0-1-wavelength-sp.out | 4.6084-19.739j | 4.6083-19.712j | 1.3e-03 |  |
| golden_printouts/bs2/eznec__decks__0070_w8jk-with-0-1-wavelength-sp.out | 4.6084-19.739j | 4.6083-19.712j | 1.3e-03 |  |
| golden_printouts/bs2/eznec__decks__0075_field-day-special-jun-84-qst.out | 28.957-30.633j | 28.957-30.498j | 3.2e-03 |  |
| golden_printouts/bs2/eznec__decks__0077_field-day-special-jun-84-qst.out | 29.4-35.668j | 29.399-35.533j | 2.9e-03 |  |
| golden_printouts/bs2/eznec__decks__0079_k5rp.out | 108.73-214.41j | 108.74-214.46j | 2.1e-04 |  |
| golden_printouts/bs2/eznec__decks__0081_n4pc-loop-cq-dec-1990.out | 8986+572.8j | 8988.3+554.96j | 2.0e-03 | q32: 8988.3+554.48j, q64: 8988.3+554.84j |
| golden_printouts/bs2/eznec__decks__0083_n4pc-loop-cq-dec-1990.out | 9692.7+555.36j | 9695.1+534.58j | 2.2e-03 |  |
| golden_printouts/bs2/eznec__decks__0113_back-yard-dipole.out | 75.022-43.221j | 75.018-43.065j | 1.8e-03 |  |
| golden_printouts/bs2/eznec__decks__0115_back-yard-dipole.out | 68.934-29.64j | 68.932-29.484j | 2.1e-03 |  |
| golden_printouts/bs2/eznec__decks__0116_40-meter-four-square-array.out | 72.801-60.285j | 72.807-60.286j | 6.4e-05 |  |
| golden_printouts/bs2/eznec_endcode_1092__invvee_apex.out | 54.451-12.378j | 54.451-12.369j | 1.6e-04 | q32: 54.451-12.369j, q64: 54.451-12.369j |
| golden_printouts/bs2/eznec_endcode_1092__synthetic_ex_endcode.out | 1.8988-2365.7j | 1.8975-2364.9j | 3.4e-04 |  |
| golden_printouts/bs2/eznec_gyrator_1134__Cardioidmodnec2.out | 36.624-20.049j | 36.634-19.875j | 4.2e-03 |  |
| golden_printouts/bs2/eznec_gyrator_1134__gyrator_current.out | 80.324+45.397j | 80.328+45.562j | 1.8e-03 |  |
| golden_printouts/bs2/eznec_ld01_1085__synthetic_ld01.out | 21.388-604.61j | 21.383-604.26j | 5.8e-04 |  |
| golden_printouts/bs2/eznec_ld23_1088__synthetic_ld23.out | 2.3649-1772j | 2.3622-1770.9j | 6.2e-04 |  |
| golden_printouts/bs2/eznec_ld5_1082__synthetic_ld5.out | 1.9011-1889.9j | 1.8988-1888.6j | 6.9e-04 |  |
| golden_printouts/bs2/eznec_ld5_virtual_1096__synthetic_ld5_virtual.out | 22.564-18.385j | 22.564-18.379j | 2.1e-04 |  |
| golden_printouts/bs2/eznec_load_probes_1110__0183.out | 85.07+45.714j | 85.073+45.765j | 5.3e-04 |  |
| golden_printouts/bs2/eznec_load_probes_1110__0202.out | 32.886-19.36j | 32.898-19.303j | 1.5e-03 |  |
| golden_printouts/bs2/eznec_multi_run_1237__two-port-ground.out | -3.6743e-09-6.0347e-09j | -3.6659e-09-6.0517e-09j | 2.7e-03 |  |
| golden_printouts/bs2/eznec_multi_run_1237__two-port-xq.out | -3.5725e-09-6.1747e-09j | -3.5641e-09-6.1929e-09j | 2.8e-03 |  |
| golden_printouts/bs2/eznec_multi_run_1237__two-port.out | -3.5725e-09-6.1747e-09j | -3.5641e-09-6.1929e-09j | 2.8e-03 |  |
| golden_printouts/bs2/eznec_ne_spherical_1257__dipole-ne1-free.out | 86.49+46.04j | 86.49+46.041j | 1.0e-05 |  |
| golden_printouts/bs2/eznec_one_field_ge_1116__WA7ARK-OCF-Load-Xfmr-TL.out | 49.476+104.52j | 49.477+104.52j | 8.6e-06 |  |
| golden_printouts/bs2/eznec_one_field_ge_1116__WA7ARK-OCF-LoadOnly.out | 274.73-1432j | 274.74-1431.9j | 6.9e-05 |  |
| golden_printouts/bs2/eznec_probe_ex_1099__synthetic_probe_ex.out | 50.783-197.08j | 50.779-197.01j | 3.4e-04 |  |
| golden_printouts/bs2/eznec_probe_ex_1099__synthetic_probe_ex_noprobe.out | 50.783-197.08j | 50.779-197.01j | 3.4e-04 |  |
| golden_printouts/bs2/eznec_simnec_1230__dipole-ex5.out | 73.463+6.62j | 73.463+6.7091j | 1.2e-03 |  |
| golden_printouts/bs2/eznec_simnec_1230__dipole-rp-norange.out | 73.463+6.62j | 73.463+6.7091j | 1.2e-03 |  |
| golden_printouts/bs2/eznec_simnec_1230__dipole-rp-range.out | 73.463+6.62j | 73.463+6.7091j | 1.2e-03 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__0225_dipole-ld4.out | 106.54+39.613j | 106.56+39.723j | 9.8e-04 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__0234_cardioid-l-network.out | 31.399+25.926j | 31.399+25.926j | 3.5e-06 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__0235_foursquare-tl.out | 13.658+4.4797j | 13.658+4.4779j | 1.2e-04 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__multisource__m1_cardioid-2-current-sources.out | 20.948-18.58j | 20.954-18.477j | 3.7e-03 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__multisource__m2_foursquare-4-current-sources.out | -1.4364-20.129j | -1.4361-20.092j | 1.8e-03 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__probes__p1_junction.out | 14.5-109.03j | 14.504-109.02j | 1.2e-04 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__probes__p3_rlc_loads.out | 60.836-123.42j | 60.856-123.4j | 1.9e-04 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__probes__p6_voltage_source_on_network.out | 31.399+25.926j | 31.399+25.926j | 3.5e-06 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__probes__p8_two_runs.out | 82.088+45.672j | 82.098+45.825j | 1.6e-03 |  |
| stable_path_goldens/nec4-bs2/eznec_nec42__probes__p9_above_and_buried_gn2.out | 45.916-5803.9j | 45.916-5803.9j | 1.7e-06 |  |
| stable_path_goldens/nec4-bs2/stable_path_b1_2298__rf8_crossing.out | 61.735+28.624j | 61.736+28.622j | 2.0e-05 |  |
| stable_path_goldens/nec5-bs2/bspline_printout_buried__ab_hub8.out | 131.92+110.25j | 131.92+110.25j | 0.0e+00 |  |
| stable_path_goldens/nec5-bs2/eznec__decks__0059_back-yard-inverted-vee.out | 39.961-66.634j | 39.96-66.633j | 1.8e-05 |  |
| stable_path_goldens/nec5-bs2/eznec__decks__0080_k5rp.out | 108.73-214.41j | 108.74-214.46j | 2.1e-04 |  |
| stable_path_goldens/nec5-bs2/eznec__decks__0084_n4pc-loop-cq-dec-1990.out | 9692.7+555.36j | 9695.1+534.58j | 2.2e-03 |  |
| stable_path_goldens/nec5-bs2/stable_path_b1_2298__rf8_crossing.out | 61.877+28.924j | 61.877+28.923j | 1.5e-05 |  |
