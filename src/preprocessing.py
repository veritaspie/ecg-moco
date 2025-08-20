"""
ECG Signal Preprocessing Module

- Cropping
- Resampling
- Filtering
- Standardization
"""
from typing import Optional

import numpy as np
import librosa
from scipy.signal import butter, resample, sosfiltfilt

from collections.abc import Iterable


def prf_divide(numerator, denominator, zero_divide_return=0.):
    mask = denominator == 0.
    if not isinstance(mask, Iterable):
        result = np.ones_like(numerator) * zero_divide_return if mask else numerator / denominator
        return result
    denominator = denominator.copy()
    denominator[mask] = 1
    result = numerator / denominator
    if not np.any(mask):
        return result
    result[mask] = zero_divide_return
    return result


class ECGProcessing:
    """
    Arguments
      sample_rate (int): Sampling rate of ECG signal to be used as model input
      use_high_pass_filter (bool)
      high_pass_filter_cut_off (float)
      high_pass_filter_order (int)
      use_low_pass_filter (bool)
      low_pass_filter_cut_off (float)
      low_pass_filter_order (int)
      signal_len_cut_sec (float): Time length of ECG signal to be used as model input (seconds)
                                  (cropping)
      num_crops (int): Number of crop segments of ECG signal to be used as model input during evaluation
                       (random cropping during training)
    """
    def __init__(
        self,
        mode: str,
        sample_rate: int,
        use_high_pass_filter: bool,
        high_pass_filter_cut_off: float,
        high_pass_filter_order: int,
        use_low_pass_filter: bool,
        low_pass_filter_cut_off: float,
        low_pass_filter_order: int,
        signal_len_cut_sec: float,
        num_crops: int = 1,
        **kwargs
    ):
        self.training = mode == 'train'
        self.crop_signal_time_length = signal_len_cut_sec
        self.num_crops = num_crops
        self.resampled_sample_rate = sample_rate
        self.filter_use = any([use_high_pass_filter, use_low_pass_filter])
        self.filters = []
        if use_high_pass_filter:
            self.filters.append(butter(high_pass_filter_order, high_pass_filter_cut_off, btype='highpass',
                                       fs=sample_rate, output='sos'))
        if use_low_pass_filter:
            self.filters.append(butter(low_pass_filter_order, low_pass_filter_cut_off, btype='lowpass',
                                       fs=sample_rate, output='sos'))

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def get_crop_params(self, signal, sample_rate):
        signal_length = signal.shape[-1]
        crop_length = int(self.crop_signal_time_length * sample_rate)
        assert signal_length >= crop_length, \
            f'{signal_length} is shorter than {crop_length}. set [signal_len_cut_sec] properly in yaml.'
        if self.training:  # random cropping
            i = int(np.random.uniform(low=0, high=signal_length - crop_length, size=1))
            return [[i, i + crop_length]]
        else:  # N crops with equal interval
            if self.num_crops == 1:
                return [[0, crop_length]]
            start_idx = np.arange(0,
                                  signal_length - crop_length + 1,
                                  (signal_length - crop_length) // (self.num_crops - 1))
            return [[start, start + crop_length] for start in start_idx]

    def cropping(self, signal, sample_rate):
        """
        Arguments:
          signal : input ECG data, shape = (N. of leads, ECG signal length)
                   i.e. 12 leads / 500Hz / 10s -> shape = (12, 5000)
        Returns:
          Cropped ECG data, shape = (N. of samples, N. of leads, cropped ECG signal length)
          i.e. 12 leads / 500Hz / 9s cut / 3 times sampling -> (3, 12, 4500)
        """
        crop_points = self.get_crop_params(signal, sample_rate)
        samples = []
        for start, end in crop_points:
            samples.append(signal[:, start:end])
        return np.stack(samples)

    def resampling(self, signal, original_sample_rate):
        """
        Arguments:
          signal : Cropped ECG data, shape = (N. of samples, N. of leads, cropped ECG signal length)
                   i.e. 12 leads / 500Hz / 9s cut / 3 times sampling -> shape = (3, 12, 4500)
        Returns:
          Resampled ECG data, shape = (N. of samples, N. of leads, resampled ECG signal length)
          i.e. 12 leads / 250Hz / 9s cut / 3 times sampling -> (3, 12, 2250)
        """
        target_length = int(signal.shape[-1] * self.resampled_sample_rate / original_sample_rate)
        resampled_signal = resample(signal, target_length, axis=-1)
        return resampled_signal

    def filtering(self, signal):
        """
        Arguments:
          signal : Cropped ECG data, shape = (N. of samples, N. of leads, cropped ECG signal length)
        Returns:
          Filtered ECG data, shape = (N. of samples, N. of leads,  cropped ECG signal length)
        """
        filtered_signal = signal
        for sos_filter in self.filters:
            filtered_signal = sosfiltfilt(sos_filter, filtered_signal)
        return filtered_signal


    def standardization(self, signal, masked_lead_indice=None):
        """
        Arguments:
          signal : Cropped ECG data, shape = (N. of samples, N. of leads, cropped ECG signal length)
        Returns:
          Standardized ECG data, shape = (N. of samples, N. of leads,  cropped ECG signal length)
        """
        outputs = []
        for sig_sample in signal:
            unmasked = sig_sample[~np.isin(np.arange(sig_sample.shape[0]), masked_lead_indice)]
            m = np.mean(unmasked)
            s = np.std(unmasked)
            sig_sample[~np.isin(np.arange(sig_sample.shape[0]), masked_lead_indice)] = prf_divide(unmasked - m, s)
            outputs.append(sig_sample)
        outputs = np.stack(outputs)
        return outputs

    def __call__(self,
                 signal: np.ndarray,
                 original_sample_rate: int,
                 on_off_set: Optional[dict] = None):
        """
        Cropping -> (Resampling) -> (Filtering) -> Standardization
        """
        samples = self.cropping(signal, original_sample_rate)
        if original_sample_rate != self.resampled_sample_rate:
            samples = self.resampling(samples, original_sample_rate)
        if self.filter_use:
            samples = self.filtering(samples)
        samples = self.standardization(samples)
        if self.training:  # Size(1, channels, *rest) -> Size(channels, *rest)
            samples = samples.squeeze(0)
        return samples

    @classmethod
    def init_from_params(cls, mode, cfg):
        kwargs = {
            'sample_rate': cfg.PREPROCESSING.SAMPLE_RATE,
            'use_high_pass_filter': cfg.PREPROCESSING.HIGH_PASS_FILTER.IS_ENABLED,
            'high_pass_filter_cut_off': cfg.PREPROCESSING.HIGH_PASS_FILTER.CUT_OFF,
            'high_pass_filter_order': cfg.PREPROCESSING.HIGH_PASS_FILTER.ORDER,
            'use_low_pass_filter': cfg.PREPROCESSING.LOW_PASS_FILTER.IS_ENABLED,
            'low_pass_filter_cut_off': cfg.PREPROCESSING.LOW_PASS_FILTER.CUT_OFF,
            'low_pass_filter_order': cfg.PREPROCESSING.LOW_PASS_FILTER.ORDER,
            'signal_len_cut_sec': cfg.PREPROCESSING.SIGNAL_LEN_CUT_SEC,
            'num_crops': cfg.PREPROCESSING.NUM_CROPS
        }
        instance = cls(mode=mode, **kwargs)
        return instance
