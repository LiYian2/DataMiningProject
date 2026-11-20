def detect_fit(self, train_data: pd.DataFrame, test_data: pd.DataFrame):
    """
    Train the model.

    :param train_data: Time series data used for training.
    """

    self.detect_hyper_param_tune(train_data)
    setattr(self.config, "task_name", "anomaly_detection")
    self.config.c_in = train_data.shape[1]
    self.model = CATCHModel(self.config)
    self.model.to(self.device)

    config = self.config
    train_data_value, valid_data = train_val_split(train_data, 0.8, None)
    self.scaler.fit(train_data_value.values)

    train_data_value = pd.DataFrame(
        self.scaler.transform(train_data_value.values),
        columns=train_data_value.columns,
        index=train_data_value.index,
    )

    valid_data = pd.DataFrame(
        self.scaler.transform(valid_data.values),
        columns=valid_data.columns,
        index=valid_data.index,
    )

    self.valid_data_loader = anomaly_detection_data_provider(
        valid_data,
        batch_size=config.batch_size,
        win_size=config.seq_len,
        step=1,
        mode="val",
    )

    self.train_data_loader = anomaly_detection_data_provider(
        train_data_value,
        batch_size=config.batch_size,
        win_size=config.seq_len,
        step=1,
        mode="train",
    )

    total_params = sum(
        p.numel() for p in self.model.parameters() if p.requires_grad
    )
    print(f"Total trainable parameters: {total_params}")

    self.early_stopping = EarlyStopping(patience=self.config.patience, verbose=True)

    train_steps = len(self.train_data_loader)
    main_params = [param for name, param in self.model.named_parameters() if 'mask_generator' not in name]

    self.optimizer = torch.optim.Adam(main_params,
                                      lr=self.config.lr)
    self.optimizerM = torch.optim.Adam(self.model.mask_generator.parameters(), lr=self.config.Mlr)

    scheduler = lr_scheduler.OneCycleLR(
        optimizer=self.optimizer,
        steps_per_epoch=train_steps,
        pct_start=self.config.pct_start,
        epochs=self.config.num_epochs,
        max_lr=self.config.lr,
    )

    schedulerM = lr_scheduler.OneCycleLR(
        optimizer=self.optimizerM,
        steps_per_epoch=train_steps,
        pct_start=self.config.pct_start,
        epochs=self.config.num_epochs,
        max_lr=self.config.Mlr,
    )

    time_now = time.time()

    for epoch in range(self.config.num_epochs):
        iter_count = 0
        train_loss = []

        epoch_time = time.time()
        self.model.train()

        step = min(int(len(self.train_data_loader) / 10), 100)
        self._bridge.epoch_start(self, epoch, train_steps, step)
        for i, (input, target) in enumerate(self.train_data_loader):
            iter_count += 1
            self.optimizer.zero_grad()

            self._bridge.batch_input(input)
            input = input.float().to(self.device)
            self._bridge.before_forward(self, input)

            output, output_complex, dcloss = self.model(input)

            output = output[:, :, :]

            rec_loss = self.criterion(output, input)

            norm_input = self.model.revin_layer(input, 'transform')
            auxi_loss = self.auxi_loss(output_complex, norm_input)

            loss = rec_loss + config.dc_lambda * dcloss + config.auxi_lambda * auxi_loss

            train_loss.append(loss.item())

            if (i + 1) % step == 0:
                self._bridge.released_step(self)

            if (i + 1) % 100 == 0:
                print(
                    "\titers: {0}, epoch: {1} | training time loss: {2:.7f} | training fre loss: {3:.7f} | training dc loss: {4:.7f}".format(
                        i + 1, epoch + 1, rec_loss.item(), auxi_loss.item(), dcloss.item()
                    )
                )
                speed = (time.time() - time_now) / iter_count
                left_time = speed * (
                        (self.config.num_epochs - epoch) * train_steps - i
                )
                print(
                    "\tspeed: {:.4f}s/iter; left time: {:.4f}s".format(
                        speed, left_time
                    )
                )
                iter_count = 0
                time_now = time.time()

            loss.backward()
            self.optimizer.step()
            self._bridge.after_main(self, loss)

        print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
        train_loss = np.average(train_loss)
        valid_loss = self.detect_validate(self.valid_data_loader, self.criterion)
        print(
            "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f}".format(
                epoch + 1, train_steps, train_loss, valid_loss
            )
        )

        self.early_stopping(valid_loss, self.model)
        if self.early_stopping.early_stop:
            print("Early stopping")
            break

        adjust_learning_rate(self.optimizer, scheduler, epoch + 1, self.config)
        adjust_learning_rate(self.optimizerM, schedulerM, epoch + 1, self.config, printout=False)
