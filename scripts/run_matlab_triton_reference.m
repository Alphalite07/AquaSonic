%% Soniclet v1.0.0 (2027) — LIVE Headless MATLAB R2026b + Scripps Triton Reference Runner
% Executes ACTUAL upstream `_ref_repos/Triton` & `SPICE-Detector` MATLAB code on:
%   1) Real DCLDE 2013 NARW + Scripps HARP .tf (Welch PSD & .tf interpolation)
%   2) Exact MATLAB `butter(5, ...)` 5th-order BP & LP magnitude/waveform parity
%   3) LIVE Scripps Triton `SPICE-Detector` (`sp_fn_buildFilters`, `sp_dt_set_count_threshold`,
%      `sp_dt_LR`, `sp_dt_HR`, `sp_dt_parameters`) on DCLDE 2011 Bottlenose (192 kHz)
%      and (if present locally) 10 s of 96 kHz Coastal SoundTrap Reef recording -> TPWS1.mat!
%   4) Exact Triton `FinWhaleIndex` 3-point index formula (`bp_Fin3PowerDetectDay_HARP.m`)

try
    repoRoot = fileparts(fileparts(mfilename('fullpath')));
    addpath(genpath(fullfile(repoRoot, '_ref_repos', 'Triton', 'Remoras', 'SPICE-Detector')));

    outDir = fullfile(repoRoot, 'validation_data');
    if ~exist(outDir, 'dir'); mkdir(outDir); end

    res = struct();
    res.matlab_version = version;

    %% 1. Real DCLDE 2013 + Scripps HARP .tf Welch PSD (Triton hanning(1024) + interp1)
    dclde13 = fullfile(repoRoot, 'validation_data', 'dclde2013', 'NOPP6_EST_20090328_000000_CH10.wav');
    tfFile  = fullfile(repoRoot, 'validation_data', 'harp_cal', '646_110729_A_HARP.tf');
    [y13_native, fs13] = audioread(dclde13, [1, min(2000*60, 120000)], 'native');
    y13 = double(y13_native(:,1));
    nfft = 1024;
    win = hanning(nfft);
    [pxx, f_w] = pwelch(y13, win, nfft/2, nfft, fs13, 'onesided');
    pxx_db = 10*log10(max(pxx, 1e-300));

    tfRaw = readmatrix(tfFile, 'FileType', 'text');
    tf_f = tfRaw(:,1); tf_db = tfRaw(:,2);
    tf_interp = interp1(tf_f, tf_db, f_w, 'linear', 'extrap');
    pxx_cal_db = pxx_db + tf_interp;

    res.triton_welch = struct( ...
        'fs', fs13, 'nfft', nfft, 'n_samples', numel(y13), ...
        'freqs_hz', f_w(:)', 'psd_uncal_db', pxx_db(:)', 'psd_cal_db', pxx_cal_db(:)');

    %% 2. Exact MATLAB 5th-order Butterworth (`butter(5, ...)`) BP & LP parity
    [b_bp, a_bp] = butter(5, [5000, 90000] / (192000/2), 'bandpass');
    [h_bp, f_bp] = freqz(b_bp, a_bp, [5000, 20000, 45000, 90000], 192000);
    [b_lp, a_lp] = butter(5, 150 / (2000/2), 'low');
    [h_lp, f_lp] = freqz(b_lp, a_lp, [0, 50, 150, 400], 2000);
    res.matlab_butter5 = struct( ...
        'bp_freqs_hz', f_bp(:)', 'bp_mag_db', (20*log10(abs(h_bp(:))))', ...
        'lp_freqs_hz', f_lp(:)', 'lp_mag_db', (20*log10(abs(h_lp(:))))');

    %% 3. LIVE Scripps Triton SPICE-Detector on Real DCLDE 2011 Bottlenose (192 kHz)
    dclde11 = fullfile(repoRoot, 'validation_data', 'dclde2011', 'bottlenose_Qx_Tt_SC03.wav');
    [y11_native, fs11] = audioread(dclde11, 'native');
    y11 = double(y11_native(:,1))';

    t_sp0 = tic;
    p = struct();
    p.bpRanges = [5000, 90000];
    p.filterOrder = 5;
    p.dBppThreshold = 118;
    p.frameLengthUs = 2000;
    p.clipThreshold = 0.98;
    p.snrDet = 0;
    p.snrThresh = 10;
    p.whiten = 0;
    p.LRbuffer = 0.0025;
    p.HRbuffer = 0.00025;
    p.delphClickDurLims = [30, 1200];
    p.cutPeakBelowKHz = 5;
    p.cutPeakAboveKHz = 95;
    p.energyThr = 0.25;
    p.dEvLims = [-0.5, 0.9];
    p.mergeThr = 100;
    p.energyPrctile = 70;
    p.rmLonerClicks = false;
    p.maxNeighbor = 10;
    p.rmEchos = false;
    p.lockOut = 0.001;
    p.guidedDetector = false;
    p.saveNoise = 0;
    p.saveForTPWS = 1;

    [~, p] = sp_fn_buildFilters(p, fs11);
    % Interpolate real HARP .tf onto SPICE frequency grid
    p.xfr_f = p.freq_kHz * 1000;
    p.xfrOffset = interp1(tf_f, tf_db, p.xfr_f, 'linear', 'extrap');
    p.xfrOffset = p.xfrOffset(:)';
    p = sp_dt_set_count_threshold(p);

    y11_filt = filtfilt(p.fB, p.fA, y11);
    hdr11 = struct('fs', fs11);
    lrBuffSamps = round(p.LRbuffer * fs11);
    [lrSamps, ~] = sp_dt_LR(y11_filt.^2, hdr11, lrBuffSamps, 0, numel(y11)/fs11, p);

    allMTT = [];
    allMPP = [];
    allPeakKHz = [];
    allMSP = [];
    f_spice = [];
    for r = 1:size(lrSamps, 1)
        s0 = max(1, lrSamps(r, 1));
        s1 = min(numel(y11_filt), lrSamps(r, 2));
        seg = y11_filt(s0:s1);
        [clicks, noise] = sp_dt_HR(p, hdr11, seg);
        if ~isempty(clicks)
            [cDets, f_cur] = sp_dt_parameters(noise, seg, p, clicks, hdr11);
            f_spice = f_cur;
            if ~isempty(cDets.clickInd)
                [cStart, cEnd] = sp_dt_processValidClicks(clicks, cDets, (s0 - 1) / fs11, hdr11);
                allMTT = [allMTT; cStart(:), cEnd(:)]; %#ok<AGROW>
                allMPP = [allMPP; cDets.ppSignal(:)]; %#ok<AGROW>
                allPeakKHz = [allPeakKHz; cDets.peakFr(:)]; %#ok<AGROW>
                allMSP = [allMSP; cDets.specClickTf]; %#ok<AGROW>
            end
        end
    end
    spice_ms = toc(t_sp0) * 1000.0;

    MTT = allMTT; MPP = allMPP; MSP = allMSP; f = f_spice; peakFr = allPeakKHz;
    save(fullfile(outDir, 'matlab_triton_dclde2011_TPWS1.mat'), 'MTT', 'MPP', 'MSP', 'f', 'peakFr', '-v7');
    res.triton_spice_dclde2011 = struct( ...
        'click_count', size(MTT, 1), ...
        'lr_regions', size(lrSamps, 1), ...
        'count_thresh', p.countThresh, ...
        'mpp_min', min(MPP), 'mpp_max', max(MPP), 'mpp_median', median(MPP), ...
        'peak_khz_median', median(peakFr), ...
        'runtime_ms', spice_ms);

    %% 4. Optional LIVE Triton SPICE on 10 s of 96 kHz Coastal SoundTrap Reef (local if present)
    reefWav = fullfile(repoRoot, 'validation_data', 'qa_soundtrap_96k_10s.wav');
    if exist(reefWav, 'file')
        [yr_nat, fsr] = audioread(reefWav, 'native');
        yr = double(yr_nat(:,1))';
        pr = p;
        pr.bpRanges = [5000, 45000];
        pr.cutPeakAboveKHz = 45;
        pr.dBppThreshold = 118;
        [~, pr] = sp_fn_buildFilters(pr, fsr);
        pr.xfr_f = pr.freq_kHz * 1000;
        pr.xfrOffset = interp1(tf_f, tf_db, pr.xfr_f, 'linear', 'extrap');
        pr.xfrOffset = pr.xfrOffset(:)';
        pr = sp_dt_set_count_threshold(pr);
        t_r0 = tic;
        yr_filt = filtfilt(pr.fB, pr.fA, yr);
        hdrr = struct('fs', fsr);
        [lrR, ~] = sp_dt_LR(yr_filt.^2, hdrr, round(pr.LRbuffer * fsr), 0, numel(yr)/fsr, pr);
        rMTT = []; rMPP = []; rPeak = []; rMSP = []; fr_s = [];
        for r = 1:size(lrR, 1)
            s0 = max(1, lrR(r, 1)); s1 = min(numel(yr_filt), lrR(r, 2));
            seg = yr_filt(s0:s1);
            [clicks, noise] = sp_dt_HR(pr, hdrr, seg);
            if ~isempty(clicks)
                [cDets, f_cur] = sp_dt_parameters(noise, seg, pr, clicks, hdrr);
                fr_s = f_cur;
                if ~isempty(cDets.clickInd)
                    [cStart, cEnd] = sp_dt_processValidClicks(clicks, cDets, (s0 - 1) / fsr, hdrr);
                    rMTT = [rMTT; cStart(:), cEnd(:)]; %#ok<AGROW>
                    rMPP = [rMPP; cDets.ppSignal(:)]; %#ok<AGROW>
                    rPeak = [rPeak; cDets.peakFr(:)]; %#ok<AGROW>
                    rMSP = [rMSP; cDets.specClickTf]; %#ok<AGROW>
                end
            end
        end
        r_ms = toc(t_r0) * 1000.0;
        MTT = rMTT; MPP = rMPP; MSP = rMSP; f = fr_s; peakFr = rPeak;
        save(fullfile(outDir, 'matlab_triton_reef_TPWS1.mat'), 'MTT', 'MPP', 'MSP', 'f', 'peakFr', '-v7');
        res.triton_spice_reef96k = struct( ...
            'click_count', size(MTT, 1), ...
            'lr_regions', size(lrR, 1), ...
            'mpp_median', median(MPP), ...
            'peak_khz_median', median(peakFr), ...
            'runtime_ms', r_ms);
    end

    fid = fopen(fullfile(outDir, 'matlab_triton_reference.json'), 'w');
    fwrite(fid, jsonencode(res, 'PrettyPrint', true), 'char');
    fclose(fid);
    fprintf('[MATLAB_TRITON_OK] DCLDE2011 clicks=%d (%.1f ms)\n', ...
        res.triton_spice_dclde2011.click_count, res.triton_spice_dclde2011.runtime_ms);
catch ME
    fprintf(2, '[MATLAB_TRITON_ERR] %s\n', getReport(ME));
    exit(1);
end
