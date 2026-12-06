# Reference data for the two-ray model tests

Two ITU Recommendations, both downloaded as PDFs from itu.int on 2026-12-06. ITU
Recommendations are free to download and copyrighted by ITU ("All rights reserved"), so the
PDFs are not stored here. This folder holds only values read from them.

## ITU-R P.527-6 (09/2021), "Electrical characteristics of the surface of the Earth"

<https://www.itu.int/rec/R-REC-P.527-6-202109-I/en>, the edition in force on 2026-12-06. The
downloaded copy carries a note that Study Group 3 made editorial amendments in 2026.

`p527_6_figure_readings.csv` holds values read by eye from these figures, with the reading
uncertainty this task allowed for each:

- Figure 2: complex relative permittivity of pure water and sea water (35 g/kg), 20 deg C,
  0.1 to 1000 GHz.
- Figure 14: silty loam soil (Table 2, soil 3), volumetric water content 0.5, 23 deg C.
- Figure 16: the same soil at water content 0.07.
- Figure 21: emissivity of sea water at normal incidence (20 deg C, 35 g/kg).
- Figure 22: emissivity of silty clay soil (Table 2, soil 4) at normal incidence, water
  content 0.5, 23 deg C.

Emissivity is 1 - |r|^2 (P.527-6 equation 90), so Figures 21 and 22 check the ground model and
the Fresnel equations together. The figures were extracted from the PDF as images and read at
the decade grid lines. The worst disagreement is sea water emissivity at 100 GHz: 0.568 computed
against about 0.59 read off Figure 21, so that point is given a 0.03 allowance. None of these
points is at 150 MHz, the frequency the simulator uses; the nearest is 0.1 GHz.

## ITU-R P.528-5 (09/2021), section 9, "Ground reflection coefficients"

<https://www.itu.int/rec/R-REC-P.528-5-202109-I/en>. Equations 67 to 77 compute the magnitude
and phase of the ground reflection coefficient by a different algebraic route from P.527-6
equations 91 and 92. `tests/test_tworay.py` implements them directly in the test (no data file)
and compares.

Two things to know when reading that section:

1. Its phase has the opposite sign: P.528-5 adds the path phase as +2 pi delta_r / lambda (its
   equation 62), so its fields vary as exp(-j 2 pi f t). The test compares the magnitude
   directly and the phase with the sign reversed.
2. Equation 75, vertical polarization, is printed as arctan2((eps sin psi) - Q, eps sin psi - P).
   The algebra requires X sin psi - Q in the first argument, matching equation 76's
   X sin psi + Q. The test uses X. With X the phase agrees with P.527-6 to within 0.01 degree;
   with eps as printed it is off by 4 to 70 degrees at grazing angles of 1 to 45 degrees
   (permittivity 15, 0.005 S/m, 150 MHz; computed once by this task, not kept as a test). So
   this looks like a misprint in the Recommendation. Read from the PDF's text layer in layout
   mode, not from a rendering of the page.
