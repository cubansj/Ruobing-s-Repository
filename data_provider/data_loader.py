import os
import numpy as np
import pandas as pd
import glob
import re
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from utils.timefeatures import time_features
from data_provider.m4 import M4Dataset, M4Meta
from data_provider.uea import subsample, interpolate_missing, Normalizer
from sktime.datasets import load_from_tsfile_to_dataframe
import warnings
from utils.augmentation import run_augmentation_single

warnings.filterwarnings('ignore')


class Dataset_ETT_hour(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0) 

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_ETT_minute(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute, 1)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


class Dataset_Custom(Dataset):
    def __init__(self, args, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        # size [seq_len, label_len, pred_len]
        self.args = args
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))

        '''
        df_raw.columns: ['date', ...(other features), target feature]
        '''
        cols = list(df_raw.columns)
        cols.remove(self.target)
        cols.remove('date')
        df_raw = df_raw[['date'] + cols + [self.target]]
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]

        df_data = df_data.select_dtypes(include=['number'])

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['date'], 1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]

        if self.set_type == 0 and self.args.augmentation_ratio > 0:
            self.data_x, self.data_y, augmentation_tags = run_augmentation_single(self.data_x, self.data_y, self.args)

        self.data_stamp = data_stamp

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

# === custom dataset ===
class Dataset_CustomPanel(Dataset):
    """
    Panel forecasting over multiple participants, each CSV is one participant.
    We stack sliding windows from all participants into one big dataset.
    Expect columns: a time column ('date' or 'datetime'), arbitrary feature cols, and 1 target col.
    """
    def __init__(self, args, root_path, flag='train', size=None,
                 features='MS', data_path='SYNTH_*.csv',
                 target='target', scale=True, timeenc=0, freq='h', seasonal_patterns=None):
        self.args = args
        if size is None:
            self.seq_len, self.label_len, self.pred_len = 96, 48, 96
        else:
            self.seq_len, self.label_len, self.pred_len = size
        assert flag in ['train', 'val', 'test']
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path

        self._build_from_many_csvs()

    def _build_from_many_csvs(self):
        import glob, os
        import numpy as np
        import pandas as pd
        from sklearn.preprocessing import StandardScaler
        from utils.timefeatures import time_features

        all_seq_x, all_seq_y, all_x_mark, all_y_mark = [], [], [], []

        # travel all matched files
        pattern = os.path.join(self.root_path, self.data_path)
        file_list = sorted(glob.glob(pattern))
        if len(file_list) == 0:
            raise FileNotFoundError(f'No files matched: {pattern}')

        for fp in file_list:
            df_raw = pd.read_csv(fp)

            # identify time column
            time_col = 'date' if 'date' in df_raw.columns else ('datetime' if 'datetime' in df_raw.columns else None)
            if time_col is None:
                raise ValueError(f'{os.path.basename(fp)} must contain a time column "date" or "datetime"')
            if time_col != 'date':
                df_raw = df_raw.rename(columns={time_col: 'date'})

            if self.target not in df_raw.columns:
                raise ValueError(f'{os.path.basename(fp)} missing target column "{self.target}"')

            # reorder columns: time, features..., target
            cols = list(df_raw.columns)
            cols.remove(self.target)
            cols.remove('date')
            df_raw = df_raw[['date'] + cols + [self.target]]

            # split borders by ratio
            num_train = int(len(df_raw) * 0.7)
            num_test  = int(len(df_raw) * 0.2)
            num_vali  = len(df_raw) - num_train - num_test
            border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
            border2s = [num_train, num_train + num_vali, len(df_raw)]
            b1, b2 = border1s[self.set_type], border2s[self.set_type]

            # select features
            if self.features in ['M', 'MS']:
                df_data = df_raw[df_raw.columns[1:]]  # drop 'date'
            elif self.features == 'S':
                df_data = df_raw[[self.target]]
            else:
                raise ValueError(f'features must be one of M/S/MS, got {self.features}')

            #  run scaler for each participant
            if self.scale:
                scaler = StandardScaler()
                train_data = df_data[border1s[0]:border2s[0]]
                scaler.fit(train_data.values)
                data = scaler.transform(df_data.values)
            else:
                data = df_data.values

            # time features
            df_stamp = df_raw[['date']][b1:b2].copy()
            df_stamp['date'] = pd.to_datetime(df_stamp['date'])
            if self.timeenc == 0:
                df_stamp['month'] = df_stamp.date.apply(lambda r: r.month)
                df_stamp['day'] = df_stamp.date.apply(lambda r: r.day)
                df_stamp['weekday'] = df_stamp.date.apply(lambda r: r.weekday())
                df_stamp['hour'] = df_stamp.date.apply(lambda r: r.hour)
                data_stamp = df_stamp.drop(['date'], axis=1).values
            else:
                data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq).transpose(1, 0)

            # select data within borders
            arr_x = data[b1:b2]
            arr_y = data[b1:b2]

            # slice sliding windows
            L = len(arr_x)
            max_idx = L - self.seq_len - self.pred_len + 1
            if max_idx < 1:
                continue  # skip too short files

            for s_begin in range(max_idx):
                s_end = s_begin + self.seq_len
                r_begin = s_end - self.label_len
                r_end = r_begin + self.label_len + self.pred_len

                seq_x = arr_x[s_begin:s_end]
                seq_y = arr_y[r_begin:r_end]
                seq_x_mark = data_stamp[s_begin:s_end]
                seq_y_mark = data_stamp[r_begin:r_end]

                all_seq_x.append(seq_x)
                all_seq_y.append(seq_y)
                all_x_mark.append(seq_x_mark)
                all_y_mark.append(seq_y_mark)

        # concatenate all samples
        if not all_seq_x:
            raise RuntimeError('No valid samples collected. Check seq_len/pred_len and file lengths.')
        self.data_x = np.stack(all_seq_x, axis=0)
        self.data_y = np.stack(all_seq_y, axis=0)
        self.data_stamp_x = np.stack(all_x_mark, axis=0)
        self.data_stamp_y = np.stack(all_y_mark, axis=0)

    def __getitem__(self, idx):
        return (self.data_x[idx], self.data_y[idx],
                self.data_stamp_x[idx], self.data_stamp_y[idx])

    def __len__(self):
        return self.data_x.shape[0]

    def inverse_transform(self, data):
        return data



class Dataset_M4(Dataset):
    def __init__(self, args, root_path, flag='pred', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=False, inverse=False, timeenc=0, freq='15min',
                 seasonal_patterns='Yearly'):
        # size [seq_len, label_len, pred_len]
        # init
        self.features = features
        self.target = target
        self.scale = scale
        self.inverse = inverse
        self.timeenc = timeenc
        self.root_path = root_path

        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]

        self.seasonal_patterns = seasonal_patterns
        self.history_size = M4Meta.history_size[seasonal_patterns]
        self.window_sampling_limit = int(self.history_size * self.pred_len)
        self.flag = flag

        self.__read_data__()

    def __read_data__(self):
        # M4Dataset.initialize()
        if self.flag == 'train':
            dataset = M4Dataset.load(training=True, dataset_file=self.root_path)
        else:
            dataset = M4Dataset.load(training=False, dataset_file=self.root_path)
        training_values = np.array(
            [v[~np.isnan(v)] for v in
             dataset.values[dataset.groups == self.seasonal_patterns]])  # split different frequencies
        self.ids = np.array([i for i in dataset.ids[dataset.groups == self.seasonal_patterns]])
        self.timeseries = [ts for ts in training_values]

    def __getitem__(self, index):
        insample = np.zeros((self.seq_len, 1))
        insample_mask = np.zeros((self.seq_len, 1))
        outsample = np.zeros((self.pred_len + self.label_len, 1))
        outsample_mask = np.zeros((self.pred_len + self.label_len, 1))  # m4 dataset

        sampled_timeseries = self.timeseries[index]
        cut_point = np.random.randint(low=max(1, len(sampled_timeseries) - self.window_sampling_limit),
                                      high=len(sampled_timeseries),
                                      size=1)[0]

        insample_window = sampled_timeseries[max(0, cut_point - self.seq_len):cut_point]
        insample[-len(insample_window):, 0] = insample_window
        insample_mask[-len(insample_window):, 0] = 1.0
        outsample_window = sampled_timeseries[
                           max(0, cut_point - self.label_len):min(len(sampled_timeseries), cut_point + self.pred_len)]
        outsample[:len(outsample_window), 0] = outsample_window
        outsample_mask[:len(outsample_window), 0] = 1.0
        return insample, outsample, insample_mask, outsample_mask

    def __len__(self):
        return len(self.timeseries)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)

    def last_insample_window(self):
        """
        The last window of insample size of all timeseries.
        This function does not support batching and does not reshuffle timeseries.

        :return: Last insample window of all timeseries. Shape "timeseries, insample size"
        """
        insample = np.zeros((len(self.timeseries), self.seq_len))
        insample_mask = np.zeros((len(self.timeseries), self.seq_len))
        for i, ts in enumerate(self.timeseries):
            ts_last_window = ts[-self.seq_len:]
            insample[i, -len(ts):] = ts_last_window
            insample_mask[i, -len(ts):] = 1.0
        return insample, insample_mask


class PSMSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = pd.read_csv(os.path.join(root_path, 'train.csv'))
        data = data.values[:, 1:]
        data = np.nan_to_num(data)
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = pd.read_csv(os.path.join(root_path, 'test.csv'))
        test_data = test_data.values[:, 1:]
        test_data = np.nan_to_num(test_data)
        self.test = self.scaler.transform(test_data)
        self.train = data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = pd.read_csv(os.path.join(root_path, 'test_label.csv')).values[:, 1:]
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class MSLSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(os.path.join(root_path, "MSL_train.npy"))
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(os.path.join(root_path, "MSL_test.npy"))
        self.test = self.scaler.transform(test_data)
        self.train = data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = np.load(os.path.join(root_path, "MSL_test_label.npy"))
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMAPSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(os.path.join(root_path, "SMAP_train.npy"))
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(os.path.join(root_path, "SMAP_test.npy"))
        self.test = self.scaler.transform(test_data)
        self.train = data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = np.load(os.path.join(root_path, "SMAP_test_label.npy"))
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):

        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SMDSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=100, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()
        data = np.load(os.path.join(root_path, "SMD_train.npy"))
        self.scaler.fit(data)
        data = self.scaler.transform(data)
        test_data = np.load(os.path.join(root_path, "SMD_test.npy"))
        self.test = self.scaler.transform(test_data)
        self.train = data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = np.load(os.path.join(root_path, "SMD_test_label.npy"))

    def __len__(self):
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class SWATSegLoader(Dataset):
    def __init__(self, args, root_path, win_size, step=1, flag="train"):
        self.flag = flag
        self.step = step
        self.win_size = win_size
        self.scaler = StandardScaler()

        train_data = pd.read_csv(os.path.join(root_path, 'swat_train2.csv'))
        test_data = pd.read_csv(os.path.join(root_path, 'swat2.csv'))
        labels = test_data.values[:, -1:]
        train_data = train_data.values[:, :-1]
        test_data = test_data.values[:, :-1]

        self.scaler.fit(train_data)
        train_data = self.scaler.transform(train_data)
        test_data = self.scaler.transform(test_data)
        self.train = train_data
        self.test = test_data
        data_len = len(self.train)
        self.val = self.train[(int)(data_len * 0.8):]
        self.test_labels = labels
        print("test:", self.test.shape)
        print("train:", self.train.shape)

    def __len__(self):
        """
        Number of images in the object dataset.
        """
        if self.flag == "train":
            return (self.train.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'val'):
            return (self.val.shape[0] - self.win_size) // self.step + 1
        elif (self.flag == 'test'):
            return (self.test.shape[0] - self.win_size) // self.step + 1
        else:
            return (self.test.shape[0] - self.win_size) // self.win_size + 1

    def __getitem__(self, index):
        index = index * self.step
        if self.flag == "train":
            return np.float32(self.train[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'val'):
            return np.float32(self.val[index:index + self.win_size]), np.float32(self.test_labels[0:self.win_size])
        elif (self.flag == 'test'):
            return np.float32(self.test[index:index + self.win_size]), np.float32(
                self.test_labels[index:index + self.win_size])
        else:
            return np.float32(self.test[
                              index // self.step * self.win_size:index // self.step * self.win_size + self.win_size]), np.float32(
                self.test_labels[index // self.step * self.win_size:index // self.step * self.win_size + self.win_size])


class UEAloader(Dataset):
    """
    Dataset class for datasets included in:
        Time Series Classification Archive (www.timeseriesclassification.com)
    Argument:
        limit_size: float in (0, 1) for debug
    Attributes:
        all_df: (num_samples * seq_len, num_columns) dataframe indexed by integer indices, with multiple rows corresponding to the same index (sample).
            Each row is a time step; Each column contains either metadata (e.g. timestamp) or a feature.
        feature_df: (num_samples * seq_len, feat_dim) dataframe; contains the subset of columns of `all_df` which correspond to selected features
        feature_names: names of columns contained in `feature_df` (same as feature_df.columns)
        all_IDs: (num_samples,) series of IDs contained in `all_df`/`feature_df` (same as all_df.index.unique() )
        labels_df: (num_samples, num_labels) pd.DataFrame of label(s) for each sample
        max_seq_len: maximum sequence (time series) length. If None, script argument `max_seq_len` will be used.
            (Moreover, script argument overrides this attribute)
    """

    def __init__(self, args, root_path, file_list=None, limit_size=None, flag=None):
        self.args = args
        self.root_path = root_path
        self.flag = flag
        self.all_df, self.labels_df = self.load_all(root_path, file_list=file_list, flag=flag)
        self.all_IDs = self.all_df.index.unique()  # all sample IDs (integer indices 0 ... num_samples-1)

        if limit_size is not None:
            if limit_size > 1:
                limit_size = int(limit_size)
            else:  # interpret as proportion if in (0, 1]
                limit_size = int(limit_size * len(self.all_IDs))
            self.all_IDs = self.all_IDs[:limit_size]
            self.all_df = self.all_df.loc[self.all_IDs]

        # use all features
        self.feature_names = self.all_df.columns
        self.feature_df = self.all_df

        # pre_process
        normalizer = Normalizer()
        self.feature_df = normalizer.normalize(self.feature_df)
        print(len(self.all_IDs))

    def load_all(self, root_path, file_list=None, flag=None):
        """
        Loads datasets from ts files contained in `root_path` into a dataframe, optionally choosing from `pattern`
        Args:
            root_path: directory containing all individual .ts files
            file_list: optionally, provide a list of file paths within `root_path` to consider.
                Otherwise, entire `root_path` contents will be used.
        Returns:
            all_df: a single (possibly concatenated) dataframe with all data corresponding to specified files
            labels_df: dataframe containing label(s) for each sample
        """
        # Select paths for training and evaluation
        if file_list is None:
            data_paths = glob.glob(os.path.join(root_path, '*'))  # list of all paths
        else:
            data_paths = [os.path.join(root_path, p) for p in file_list]
        if len(data_paths) == 0:
            raise Exception('No files found using: {}'.format(os.path.join(root_path, '*')))
        if flag is not None:
            data_paths = list(filter(lambda x: re.search(flag, x), data_paths))
        input_paths = [p for p in data_paths if os.path.isfile(p) and p.endswith('.ts')]
        if len(input_paths) == 0:
            pattern='*.ts'
            raise Exception("No .ts files found using pattern: '{}'".format(pattern))

        all_df, labels_df = self.load_single(input_paths[0])  # a single file contains dataset

        return all_df, labels_df

    def load_single(self, filepath):
        df, labels = load_from_tsfile_to_dataframe(filepath, return_separate_X_and_y=True,
                                                             replace_missing_vals_with='NaN')
        labels = pd.Series(labels, dtype="category")
        self.class_names = labels.cat.categories
        labels_df = pd.DataFrame(labels.cat.codes,
                                 dtype=np.int8)  # int8-32 gives an error when using nn.CrossEntropyLoss

        lengths = df.applymap(
            lambda x: len(x)).values  # (num_samples, num_dimensions) array containing the length of each series

        horiz_diffs = np.abs(lengths - np.expand_dims(lengths[:, 0], -1))

        if np.sum(horiz_diffs) > 0:  # if any row (sample) has varying length across dimensions
            df = df.applymap(subsample)

        lengths = df.applymap(lambda x: len(x)).values
        vert_diffs = np.abs(lengths - np.expand_dims(lengths[0, :], 0))
        if np.sum(vert_diffs) > 0:  # if any column (dimension) has varying length across samples
            self.max_seq_len = int(np.max(lengths[:, 0]))
        else:
            self.max_seq_len = lengths[0, 0]

        # First create a (seq_len, feat_dim) dataframe for each sample, indexed by a single integer ("ID" of the sample)
        # Then concatenate into a (num_samples * seq_len, feat_dim) dataframe, with multiple rows corresponding to the
        # sample index (i.e. the same scheme as all datasets in this project)

        df = pd.concat((pd.DataFrame({col: df.loc[row, col] for col in df.columns}).reset_index(drop=True).set_index(
            pd.Series(lengths[row, 0] * [row])) for row in range(df.shape[0])), axis=0)

        # Replace NaN values
        grp = df.groupby(by=df.index)
        df = grp.transform(interpolate_missing)

        return df, labels_df

    def instance_norm(self, case):
        if self.root_path.count('EthanolConcentration') > 0:  # special process for numerical stability
            mean = case.mean(0, keepdim=True)
            case = case - mean
            stdev = torch.sqrt(torch.var(case, dim=1, keepdim=True, unbiased=False) + 1e-5)
            case /= stdev
            return case
        else:
            return case

    def __getitem__(self, ind):
        batch_x = self.feature_df.loc[self.all_IDs[ind]].values
        labels = self.labels_df.loc[self.all_IDs[ind]].values
        if self.flag == "TRAIN" and self.args.augmentation_ratio > 0:
            num_samples = len(self.all_IDs)
            num_columns = self.feature_df.shape[1]
            seq_len = int(self.feature_df.shape[0] / num_samples)
            batch_x = batch_x.reshape((1, seq_len, num_columns))
            batch_x, labels, augmentation_tags = run_augmentation_single(batch_x, labels, self.args)

            batch_x = batch_x.reshape((1 * seq_len, num_columns))

        return self.instance_norm(torch.from_numpy(batch_x)), \
               torch.from_numpy(labels)

    def __len__(self):
        return len(self.all_IDs)


# ===== CSVHFZBMILoader: HFZBMI multi-class classification (NO undersampling) =====
try:
    Normalizer  # noqa
except NameError:
    class Normalizer:
        def normalize(self, df: pd.DataFrame) -> pd.DataFrame:
            return df

def _norm_name(s: str) -> str:
    return re.sub(r'[^a-z0-9]+', '', str(s).strip().lower())

class CSVHFZBMILoader(Dataset):
    """
    from data/individual_attributes.csv & data/PA_synthetic/SYNTH_*.csv build dataset for HFZBMI classification:
    - label: indiv['HFZBMI'] -> label_code
    - append static features from indiv
    - data splitting: TRAIN/VAL/TEST
    - no undersampling
    """

    def __init__(self, args, root_path, file_list=None, limit_size=None, flag=None):
        """
        flag: 'TRAIN' / 'VAL' / 'TEST'
            --split_ratio  float train (default 0.8)
            --val_ratio    float (default 0.0) validation proportion from train if >0
            --split_seed   int   random seed (defeault 42)
        """
        from sklearn.model_selection import train_test_split

        self.args = args
        self.root_path = root_path
        self.flag = flag

        self.all_df, self.labels_df = self._build_from_csv(root_path)

        all_ids = np.array(sorted(self.labels_df.index.tolist()))
        if limit_size is not None:
            k = int(limit_size if limit_size > 1 else max(1, limit_size * len(all_ids)))
            all_ids = all_ids[:k]

        split_ratio = float(getattr(args, "split_ratio", 0.8))
        val_ratio   = float(getattr(args, "val_ratio", 0.2))
        split_seed  = int(getattr(args, "split_seed", 42))

        y_all = self.labels_df.loc[all_ids, 0].values
        tr_ids, te_ids = train_test_split(
            all_ids, test_size=(1.0 - split_ratio), random_state=split_seed, stratify=y_all
        )
        if val_ratio > 0:
            y_tr = self.labels_df.loc[tr_ids, 0].values
            tr_ids, va_ids = train_test_split(
                tr_ids, test_size=val_ratio, random_state=split_seed, stratify=y_tr
            )
        else:
            va_ids = np.array([], dtype=tr_ids.dtype)

        self._ids_all = all_ids
        self._ids_tr  = np.array(sorted(tr_ids.tolist()))
        self._ids_val = np.array(sorted(va_ids.tolist()))
        self._ids_te  = np.array(sorted(te_ids.tolist()))

        if self.flag == 'TRAIN':
            self.all_IDs = self._ids_tr
        elif self.flag == 'VAL':
            self.all_IDs = self._ids_val if len(self._ids_val) else self._ids_te
        else:
            self.all_IDs = self._ids_te

        self.feature_df = self.all_df.loc[self.all_IDs]

        drop_keys = ['hfzbmi', 'label', 'target', 'participant', 'pid', 'id']
        leak_cols = [c for c in self.feature_df.columns if any(k in str(c).lower() for k in drop_keys)]
        if leak_cols:
            self.feature_df = self.feature_df.drop(columns=leak_cols, errors='ignore')

        normalizer = Normalizer()
        self.feature_df = normalizer.normalize(self.feature_df)

        self.feature_df = self.feature_df.apply(pd.to_numeric, errors='coerce')
        self.feature_df = self.feature_df.astype(np.float32)

        self.feature_names = self.feature_df.columns
        lengths = self.feature_df.groupby(level=0).size().values
        self.max_seq_len = int(lengths.max())

        try:
            import collections
            dist_all = collections.Counter(self.labels_df.loc[self._ids_all, 0].tolist())
            dist_tr  = collections.Counter(self.labels_df.loc[self._ids_tr, 0].tolist())
            dist_te  = collections.Counter(self.labels_df.loc[self._ids_te, 0].tolist())
            dist_val = collections.Counter(self.labels_df.loc[self._ids_val, 0].tolist()) if len(self._ids_val) else {}
            print(f"[CSVHFZBMI] split -> all:{len(self._ids_all)} train:{len(self._ids_tr)} val:{len(self._ids_val)} test:{len(self._ids_te)}")
            print(f"[CSVHFZBMI] label dist  all:{dict(dist_all)}")
            print(f"[CSVHFZBMI] label dist train:{dict(dist_tr)}")
            if dist_val: print(f"[CSVHFZBMI] label dist  val:{dict(dist_val)}")
            print(f"[CSVHFZBMI] label dist test:{dict(dist_te)}")
            static_cols = [c for c in self.feature_df.columns if str(c).startswith("static_")]
            print(f"[DEBUG][static check] feature columns: {static_cols[:8]}{'...' if len(static_cols)>8 else ''}")
        except Exception:
            pass

    def __len__(self):
        return len(self.all_IDs)

    def __getitem__(self, ind):
        sid = self.all_IDs[ind]
        x = self.feature_df.loc[sid].to_numpy(dtype=np.float32, na_value=np.nan)  # (L_i, D)
        y = int(self.labels_df.loc[sid].values.reshape(-1)[0])
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

    def _build_from_csv(self, root_path):
        indiv_path = os.path.join(root_path, "data", "individual_attributes.csv")
        synth_glob = os.path.join(root_path, "data", "PA_synthetic", "SYNTH_*.csv")
        if not os.path.exists(indiv_path):
            raise FileNotFoundError(f"未找到标签表：{indiv_path}")

        indiv = pd.read_csv(indiv_path)
        if "participant_id" not in indiv.columns:
            raise ValueError("individual_attributes.csv 缺少列 participant_id")
        if "HFZBMI" not in indiv.columns:
            raise ValueError("individual_attributes.csv 缺少列 HFZBMI（作为分类目标）")

        indiv = indiv.copy()
        indiv["participant_id_num"] = pd.to_numeric(indiv["participant_id"], errors="coerce")
        use_numeric_pid = not indiv["participant_id_num"].isna().any()

        labels_raw = indiv[["participant_id", "participant_id_num", "HFZBMI"]].copy()
        labels_raw["HFZBMI"] = labels_raw["HFZBMI"].astype("category")
        self.class_names = labels_raw["HFZBMI"].cat.categories
        labels_raw["label_code"] = labels_raw["HFZBMI"].cat.codes

        orig_cols = list(indiv.columns)
        norm2orig = { _norm_name(c): c for c in orig_cols }
        age_keys    = ["age", "ageyears", "years", "age_years"]
        gender_keys = ["gender", "sex", "biologicalsex", "sexatbirth", "genderidentity", "genderid"]

        def _find_col(keys):
            for nrm, orig in norm2orig.items():
                for k in keys:
                    if k in nrm: 
                        return orig
            return None

        age_col    = _find_col(age_keys)
        gender_col = _find_col(gender_keys)
        print(f"[static][detect] age_col={age_col}  gender_col={gender_col}")

        # select static features
        if age_col or gender_col:
            sel = ["participant_id"] + [c for c in [age_col, gender_col] if c]
            static_df = indiv[sel].copy()
        else:
            static_df = indiv[["participant_id"]].copy()

        # age: mid impute
        if age_col and age_col in static_df.columns:
            static_df[age_col] = pd.to_numeric(static_df[age_col], errors="coerce")
            if static_df[age_col].notna().any():
                med = static_df[age_col].median()
                static_df[age_col] = static_df[age_col].fillna(med)
            else:
                static_df = static_df.drop(columns=[age_col])

        # gender: one-hot encode
        if gender_col and gender_col in static_df.columns:
            g = static_df[gender_col]
            g_num = pd.to_numeric(g, errors="coerce")
            if g_num.notna().mean() >= 0.5:
                g_mapped = g_num.map({1: "M", 2: "F"})
                gender_oh = pd.get_dummies(g_mapped.astype("category"),
                                           prefix="static_gender", dummy_na=True)
            else:
                gender_oh = pd.get_dummies(g.astype("category"),
                                           prefix="static_gender", dummy_na=True)
            static_df = pd.concat([static_df.drop(columns=[gender_col]), gender_oh], axis=1)

        for c in list(static_df.columns):
            if c != "participant_id" and not str(c).startswith("static_"):
                static_df = static_df.rename(columns={c: f"static_{c}"})

        # set up static lookup
        static_df["pid_basename"] = static_df["participant_id"].astype(str).str.replace(r"\.csv$", "", regex=True)
        static_df["pid_base_nz"]  = static_df["pid_basename"].str.replace(r"^SYNTH_0+", "SYNTH_", regex=True)
        static_lookup    = static_df.set_index("pid_basename")
        static_lookup_nz = static_df.set_index("pid_base_nz")
        static_feature_names = [c for c in static_df.columns if c not in ["participant_id","pid_basename","pid_base_nz"]]
        print("[static][detect] final static cols:", static_feature_names)

        # collect time series files
        file_list = sorted(glob.glob(synth_glob))
        if len(file_list) == 0:
            raise FileNotFoundError(f"未找到任何时序文件：{synth_glob}")

        print(f"[CSVHFZBMI] found  {len(file_list)} SYNTH_*.csv")
        print(f"[CSVHFZBMI] label num: {len(labels_raw)}")

        re_num = re.compile(r"SYNTH_(\d+)\.csv$", re.IGNORECASE)
        big_frames, label_codes = [], []
        sample_idx = 0
        matched_files = skipped_noid = skipped_nolabel = skipped_nofeats = 0

        for fp in file_list:
            fname = os.path.basename(fp)
            m = re_num.search(fname)
            if not m:
                skipped_noid += 1
                continue
            pid_digits = m.group(1)
            pid_basename = os.path.splitext(fname)[0]
            pid_base_nz  = re.sub(r"^SYNTH_0+", "SYNTH_", pid_basename)

            df = pd.read_csv(fp)

            time_col = "date" if "date" in df.columns else ("datetime" if "datetime" in df.columns else None)
            if time_col is not None:
                df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
                if df[time_col].notna().any():
                    df = df.sort_values(time_col)

            # select numeric features
            feat_df = df.select_dtypes(include=["number"]).copy()
            if feat_df.shape[1] == 0:
                skipped_nofeats += 1
                continue

            if use_numeric_pid:
                try:
                    pid_num = int(pid_digits)
                    row = labels_raw.loc[labels_raw["participant_id_num"] == pid_num]
                except Exception:
                    row = None
            else:
                row = None
            if (row is None) or row.empty:
                row = labels_raw.loc[labels_raw["participant_id"].astype(str) == pid_basename]
            if (row is None) or row.empty:
                row = labels_raw.loc[
                    labels_raw["participant_id"].astype(str).str.replace(r"^SYNTH_0+", "SYNTH_", regex=True)
                    == pid_base_nz
                ]
            if (row is None) or row.empty:
                skipped_nolabel += 1
                continue

            label_code = int(row["label_code"].iloc[0])

            # append static features    
            srow = None
            if pid_basename in static_lookup.index:
                srow = static_lookup.loc[pid_basename]
            elif pid_base_nz in static_lookup_nz.index:
                srow = static_lookup_nz.loc[pid_base_nz]

            if (srow is not None) and len(static_feature_names) > 0:
                s = srow[static_feature_names] if isinstance(srow, pd.Series) else srow.iloc[0][static_feature_names]
                static_block = pd.DataFrame(
                    np.repeat(s.values.reshape(1, -1), repeats=len(feat_df), axis=0),
                    columns=static_feature_names,
                    index=feat_df.index
                ).astype(np.float32)
                feat_df = pd.concat([feat_df, static_block], axis=1)

            feat_df.index = pd.Index([sample_idx] * len(feat_df))
            big_frames.append(feat_df)
            label_codes.append((sample_idx, label_code))
            matched_files += 1
            sample_idx += 1

        """ print(f"[CSVHFZBMI] 成功匹配并收集的样本数：{matched_files}")
        if skipped_noid:    print(f"[CSVHFZBMI] 跳过（文件名无 PID）：{skipped_noid}")
        if skipped_nolabel: print(f"[CSVHFZBMI] 跳过（individual 无对应标签）：{skipped_nolabel}")
        if skipped_nofeats: print(f"[CSVHFZBMI] 跳过（无数值特征）：{skipped_nofeats}")

        if len(big_frames) == 0:
            print("[CSVHFZBMI][DEBUG] 示例文件名：", [os.path.basename(x) for x in file_list[:5]])
            print("[CSVHFZBMI][DEBUG] individual participant_id（示例）:",
                  labels_raw["participant_id"].astype(str).head(10).tolist())
            raise RuntimeError("没有收集到有效样本。请检查文件名与 participant_id 的对应关系、目录名是否为 PA_synthetic、以及 root_path 是否正确。")
 """
        all_df = pd.concat(big_frames, axis=0)
        labels_df = pd.DataFrame(
            data=[code for _, code in label_codes],
            index=[sid for sid, _ in label_codes],
            columns=[0],
            dtype=np.int64,
        )
        return all_df, labels_df

# global colleate_fn_panel
def collate_fn_panel(batch, max_len=None):
    xs, ys = zip(*batch)
    lengths = [x.shape[0] for x in xs]
    D = xs[0].shape[1]
    T = max_len if (max_len is not None) else max(lengths)
    B = len(xs)
    batch_x = np.zeros((B, T, D), dtype=np.float32)
    pad_mask = np.zeros((B, T), dtype=np.bool_)
    for i, x in enumerate(xs):
        L = min(x.shape[0], T)
        batch_x[i, :L] = x[:L]
        pad_mask[i, :L] = True
    labels = np.array(ys, dtype=np.int64)
    return torch.from_numpy(batch_x), torch.from_numpy(labels), torch.from_numpy(pad_mask)
# ===== end of CSVHFZBMILoader =====
