def detect_label(self, test: pd.DataFrame) -> np.ndarray:
    test = pd.DataFrame(
        self.scaler.transform(test.values), columns=test.columns, index=test.index
    )
    self.model.load_state_dict(self.early_stopping.check_point)

    if self.model is None:
        raise ValueError("Model not trained. Call the fit() function first.")

    config = self.config

    self.test_data_loader = anomaly_detection_data_provider(
        test,
        batch_size=config.batch_size,
        win_size=config.seq_len,
        step=1,
        mode="test",
    )

    self.thre_loader = anomaly_detection_data_provider(
        test,
        batch_size=config.batch_size,
        win_size=config.seq_len,
        step=1,
        mode="thre",
    )

    attens_energy = []

    self.model.to(self.device)
    self.model.eval()
    self.temp_anomaly_criterion = nn.MSELoss(reduce=False)
    self.freq_anomaly_criterion = frequency_criterion(config)
    with torch.no_grad():
        for i, (batch_x, batch_y) in enumerate(self.train_data_loader):
            batch_x = batch_x.float().to(self.device)
            # reconstruction
            outputs, _, _ = self.model(batch_x)
            # criterion
            temp_score = torch.mean(self.temp_anomaly_criterion(batch_x, outputs), dim=-1)
            freq_score = torch.mean(self.freq_anomaly_criterion(batch_x, outputs), dim=-1)

            score = (temp_score + config.score_lambda * freq_score).detach().cpu().numpy()
            attens_energy.append(score)

    attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
    train_energy = np.array(attens_energy)
    _bridge_save_energy('threshold_train_energy.npy', train_energy)

    # (2) find the threshold
    attens_energy = []
    test_labels = []
    with torch.no_grad():
        for i, (batch_x, batch_y) in enumerate(self.test_data_loader):
            batch_x = batch_x.float().to(self.device)
            # reconstruction
            outputs, _, _ = self.model(batch_x)
            # criterion
            temp_score = torch.mean(self.temp_anomaly_criterion(batch_x, outputs), dim=-1)
            freq_score = torch.mean(self.freq_anomaly_criterion(batch_x, outputs), dim=-1)
            score = (temp_score + config.score_lambda * freq_score).detach().cpu().numpy()
            attens_energy.append(score)
            test_labels.append(batch_y)

    attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
    test_energy = np.array(attens_energy)
    _bridge_save_energy('threshold_test_energy.npy', test_energy)
    combined_energy = np.concatenate([train_energy, test_energy], axis=0)

    attens_energy = []
    test_labels = []
    with torch.no_grad():
        for i, (batch_x, batch_y) in enumerate(self.thre_loader):
            batch_x = batch_x.float().to(self.device)
            # reconstruction
            outputs, _, _ = self.model(batch_x)
            # criterion
            temp_score = torch.mean(self.temp_anomaly_criterion(batch_x, outputs), dim=-1)
            freq_score = torch.mean(self.freq_anomaly_criterion(batch_x, outputs), dim=-1)
            score = (temp_score + config.score_lambda * freq_score).detach().cpu().numpy()
            attens_energy.append(score)
            test_labels.append(batch_y)

            print(
                "\t testing time loss: {0} | \n\t testing fre loss: {1}".format(
                    temp_score.detach().cpu().numpy()[0,:5], freq_score.detach().cpu().numpy()[0,:5]
                )
            )

    attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
    test_energy = np.array(attens_energy)

    if not isinstance(self.config.anomaly_ratio, list):
        self.config.anomaly_ratio = [self.config.anomaly_ratio]

    preds = {}
    for ratio in self.config.anomaly_ratio:
        threshold = np.percentile(combined_energy, 100 - ratio)
        _bridge_save_threshold(ratio, threshold, combined_energy)
        preds[ratio] = (test_energy > threshold).astype(int)

    return preds, test_energy
