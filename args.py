import torch
import os

class Config(object):
    def __init__(self):
        self.input_mode = 'both'  # 'raw' or 'tf'or'both'
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        self.num_fold = 10
        self.num_classes = 5
        self.num_epochs = 150              
        self.batch_size = 8
        self.pad_size = 29                 
        self.learning_rate = 5e-6
        self.dropout = 0.5                  
        self.dim_model = 128           
        self.forward_hidden = 1024        
        self.fc_hidden = 256              
        self.num_head = 16
        self.num_encoder = 16               
        self.num_encoder_multi = 4         
        self.raw_seq_len = 3000     
        self.raw_feature_dim = 1     
        self.class_weights = [1,1,1,1,1] 
        self.class_names = ['W', 'N1', 'N2', 'N3', 'R']  # sleep stages

class Path(object):
    def __init__(self):
        self.path_S3_data = 'dataset/ISRUC_S3/data'
        self.path_s3labels= 'data/ISRUC_S3/data_array/raw_data/labels'
        self.path_raws3_data = 'data/ISRUC_S3/data_array/raw_data'
        self.path_full_raws3='data/ISRUC_S3/data_array/full_raw'
        self.path_TFs3 = 'data/ISRUC_S3/data_array/TF_data'

        self.path_PSG = 'dataset/sleepEDF-20/sleep-telemetry'
        self.path_hypnogram = 'dataset/sleepEDF-20/Hypnogram'
        self.path_raw_data = 'data/sleepEDF-20/data_array/raw_data'
        self.path_labels = 'data/sleepEDF-20/data_array/raw_data/labels'
        self.path_TF = 'data/sleepEDF-20/data_array/TF_data'
        self.path_full_raw='data/sleepEDF-20/data_array/full_raw'

        if not os.path.exists(self.path_hypnogram):
            os.makedirs(self.path_hypnogram)

        if not os.path.exists(self.path_raw_data):
            os.makedirs(self.path_raw_data)

        if not os.path.exists(self.path_TF):
            os.makedirs(self.path_TF)
            
        if not os.path.exists(self.path_TFs3):
            os.makedirs(self.path_TFs3)

