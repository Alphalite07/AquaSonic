function export_triton_golden_fixtures(audio_path, tf_path, out_json_path)
% Export golden reference outputs from MATLAB Triton (pwelch + hanning + .tf)
% so AquaSonic's `cargo test` can verify < 1e-5 dB numerical parity.

[x_int, fs] = audioread(audio_path, 'native');
x = double(x_int(:, 1));
nfft = 1024;
win = hanning(nfft);
noverlap = round(0.5 * nfft);

[pxx, f] = pwelch(x - mean(x), win, noverlap, nfft, fs, 'onesided');
psd_db = 10 * log10(max(pxx, 1e-300));

if nargin >= 2 && ~isempty(tf_path)
    tf = readmatrix(tf_path, 'FileType', 'text');
    tf_interp = interp1(tf(:,1), tf(:,2), f, 'linear', 'extrap');
    psd_cal_db = psd_db + tf_interp;
else
    psd_cal_db = psd_db;
end

fixture = struct( ...
    'audio_path', audio_path, ...
    'sample_rate', fs, ...
    'nfft', nfft, ...
    'freqs_hz', f(:)', ...
    'welch_psd_db', psd_db(:)', ...
    'welch_cal_db', psd_cal_db(:)' ...
);

fid = fopen(out_json_path, 'w');
fwrite(fid, jsonencode(fixture), 'char');
fclose(fid);
fprintf('Saved MATLAB Triton golden parity fixture -> %s\n', out_json_path);
end