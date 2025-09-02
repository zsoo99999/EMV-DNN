import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.utils import to_categorical
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import tensorflow as tf
from keras import regularizers

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Apply label encoding to each nucleotide column
encoder = LabelEncoder()

# Assuming columns to be encoded are from 'chr1_504082' onward
encoded_data_23 = df_cnv_nohealthy.apply(encoder.fit_transform)

# Replace 'your_target_column' with the column containing the target variable (labels)
X = encoded_data_23.drop(columns=['patient_id','label','class_encoded','class_grouped_final']) # ,'binary'
y = df_cnv_nohealthy['class_encoded']

# Split the data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=24)

num_classes = len(np.unique(y))  # Number of unique classes

# Function to create the generator model
def create_EMVDNN_multiclass(input_shape):
    model = Sequential()

    model.add(Dense(units=128, activation='tanh',  input_shape=input_shape, kernel_regularizer=regularizers.l1(0.01)))
    model.add(BatchNormalization())
    model.add(Dropout(0.5))
    
    model.add(Dense(units=96, activation='tanh',  input_shape=input_shape, kernel_regularizer=regularizers.l1(0.01)))
    model.add(BatchNormalization())
    model.add(Dropout(0.2))
    
    model.add(Dense(units=64, activation='softmax',  input_shape=input_shape, kernel_regularizer=regularizers.l1(0.01)))
    model.add(BatchNormalization())
    model.add(Dropout(0.1))

    model.add(Dense(units=32, activation='softmax',  input_shape=input_shape, kernel_regularizer=regularizers.l1(0.01)))
    model.add(BatchNormalization())
    model.add(Dropout(0.1))
    
    model.add(Dense(units=num_classes, activation='softmax', kernel_regularizer=regularizers.l1(0.01)))
    return model

# Define the input shape of the model
input_shape = (X_train.shape[1:])  # Replace 'your_input_shape' with the appropriate input shape

# Create the EMV-DNN model
EMV-DNN_model = create_EMVDNN_multiclass(input_shape)

# Compile the generator model
EMV-DNN_model.compile(loss='sparse_categorical_crossentropy', optimizer=Adam(learning_rate=0.0085), metrics=['accuracy'])

# Print the summary of the generator model
EMV-DNN_model.summary()

# Compile the generator model
EMV-DNN_model.fit(X_train, y_train,
                    validation_data=(X_test, y_test),
                    epochs=40, batch_size=32)

