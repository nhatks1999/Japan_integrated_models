# Japan_integrated_models
Trained models and Python scripts for predicting PGA and 5%-damped PSA (0.01–10 s) in Japan. The repository includes a base-case ground motion model (GMM) and six site amplification models that use Vs30 and Cs, Vs profiles, and/or HVSR curves.

To run a prediction, enter your data from row 2 onward in each input file. Please do not change the column names in row 1.

For the ANN-based base-case GMM, the following inputs are required:
- Mw: moment magnitude
- Event depth (km)
- ET Interface: 1 for interface events, 0 otherwise
- ET Crustal: 1 for crustal events, 0 otherwise
- ET Slab: 1 for slab events, 0 otherwise
- FM Normal: 1 for normal faulting, 0 otherwise
- FM Reverse: 1 for reverse faulting, 0 otherwise
- FM Strike-slip: 1 for strike-slip faulting, 0 otherwise
- Region: 1 if affected by volcanic effects, 0 otherwise
- Rrup: rupture distance (km)
- Vs30: time-averaged shear-wave velocity in the upper 30 m (m/s)
- Address, Event Code, and Station Code can be left blank.

For the site amplification models, all cases require the reference PSA in natural logarithm units (PSA in m/s2), which is the prediction of the base-case GMM with Vs30 = 1100 m/s. The site inputs for each case are:
- Cases 1 and 2: Vs30 and Cs (the largest shear-wave velocity contrast between adjacent layers)
- Case 3: Vs profile to 30 m depth
- Case 4: Vs profile to 100 m depth
- Case 5: HVSR curve
- Case 6: HVSR curve and Vs profile to 100 m depth

The reference PSA and site inputs are provided in separate files. Therefore, each recording must have the same Motion_ID, Event, and Station in all xxx_new.xlsx files.

The site amplification models output the natural logarithm of the amplification factor, ln(AF). The surface ground motion is then obtained as ln(PSA) = ln(PSAref) + ln(AF).

Example inputs and predictions are provided in each folder for validation.
